"""
Smartphone fundus optics: four artefacts of a cheap handheld phone with a 20D
clip-on condensing lens, simulated on RGB fundus images in PyTorch.

This complements camera.py, which models centred pupil vignetting, a colour
cast, haze, a reflex arc, UNIFORM blur, resolution loss, sensor noise and JPEG.
None of the four effects here is in camera.py, and this module neither imports
nor changes it (its CAMERA_VERSION gates a results cache).

Effects, applied in the order light meets them:
  1. illumination  The phone's LED sits beside its lens, so the flash enters the
                   eye off axis. The lit patch on the retina has a hotspot away
                   from the field centre and falls off toward the far side. It is
                   a gain on the retina itself, so it comes first and everything
                   after it acts on the unevenly lit scene.
  2. defocus       The 20D lens forms an aerial image of a curved retina; with
                   focus set on the centre, the periphery of that aerial image is
                   out of focus. Sharp centre, blur growing toward the rim.
  3. chromatic     The lenses then image the aerial image onto the sensor with a
                   slightly different magnification per wavelength (lateral
                   chromatic aberration): red and blue are resampled radially
                   about the optical centre, green is the reference and is never
                   resampled. At these magnitudes 2 and 3 nearly commute.
  4. glare         Back reflections of the flash from the cornea and lens
                   surfaces: stray light that never passed through the retinal
                   image, added at the sensor on top of everything else.
  Then the sensor clips to [0, 1], once, at the end. A hotspot pushed above 1 by
  the gain therefore still spreads under blur before it saturates, as it would on
  a real sensor.

Conventions. Images are float tensors in [0, 1], (3, H, W) or (B, 3, H, W).
Pixel (row i, col j) has its centre at y = i, x = j; x runs right, y runs down.
Angles are in radians measured from +x toward +y (clockwise on screen). All
positions in the parameters are in FIELD-RADIUS units relative to the centre of
the circular fundus field, which is estimated from each input image (see
field_geometry). Blur sigmas and fringe widths are in pixels.

numpy samples the parameters (sample_params), torch does the pixels
(apply_optics). apply_optics is pure and deterministic and runs on whatever
device the image is on.

MAGNITUDES. Every range below is JUDGEMENT. I set them by eye on the synthetic
fundus in demo_optics_degrade.py so that severity 1 looks like a bad but still
readable handheld capture. No paper was opened to set any number, and none was
checked against real smartphone fundus photos. The list of WHICH artefacts
occur follows the sources camera.py cites (Iqbal 2021; Wintergerst et al. 2020);
those were not re-read for this module. Each magnitude is severity times a
uniform draw between the two values given; "shape" values are not scaled.
  illumination  hotspot offset 0.30 to 0.60 field radii; falloff alpha 0.40 to
                0.80; exponent p 1.5 to 2.5 (shape); peak gain 1 + 0.05 to 0.25
  defocus       peripheral sigma 2.5 to 4.0 px; sharp radius 1 - (0.40 to 0.70);
                ramp exponent 1.0 to 2.0 (shape)
  chromatic     red and blue edge shift 0.8 to 2.5 px each, opposite signs, sign
                random; cubic share 0 to 0.5 (shape); optical centre offset 0 to
                0.10 field radii (misalignment, not scaled)
  glare         ceil(severity * k) spots, k uniform in 1..5; core radius 0.020 to
                0.045 field radii; halo sd 2.5 to 4.0 core radii (shape); halo
                peak 0.15 to 0.35; spot centres within 0.85 field radii, normal
                with sd 0.30 field radii around the hotspot
The pixel values were judged at 512 x 512 with a field radius near 235 px.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

OPTICS_VERSION = "optics-v1"
EFFECTS = ("illumination", "defocus", "chromatic", "glare")    # the order light meets them

FIELD_THRESHOLD = 0.06       # Rec. 601 luma; the black surround of a fundus photo sits below it
MIN_FIELD_FRACTION = 0.05    # a field smaller than this share of the frame is not trusted
MIN_SIDE = 64                # the widest blur kernel needs this much image to reflect-pad

HOTSPOT_OFFSET = (0.30, 0.60)
FALLOFF_ALPHA = (0.40, 0.80)
FALLOFF_POWER = (1.5, 2.5)
PEAK_GAIN_EXTRA = (0.05, 0.25)
DEFOCUS_SIGMA_PX = (2.5, 4.0)
DEFOCUS_SHARP_SHRINK = (0.40, 0.70)
DEFOCUS_GAMMA = (1.0, 2.0)
DEFOCUS_STEP_PX = 0.5        # spacing of the blur ladder; the brief allowed up to about 0.75
CA_EDGE_SHIFT_PX = (0.8, 2.5)
CA_CUBIC = (0.0, 0.5)
CA_CENTRE_OFFSET = (0.0, 0.10)
GLARE_MAX_SPOTS = 5
GLARE_SPREAD = 0.30
GLARE_MAX_RADIUS = 0.85
GLARE_CANDIDATES = 8         # fixed draw count per spot, so a seed means the same thing at any severity
GLARE_CORE_RADIUS = (0.020, 0.045)
GLARE_ASPECT = (1.0, 1.6)
GLARE_HALO_SCALE = (2.5, 4.0)
GLARE_HALO_AMP = (0.15, 0.35)
GLARE_CORE_GAIN = 2.0        # core = min(1, 2 exp(-rho^6)): flat white out to rho = 0.94 core radii
GLARE_SUPER_ORDER = 3
GLARE_MIN_CORE_PX = 1e-3     # keeps a vanishing severity from dividing by zero


@dataclass(frozen=True)
class FieldGeometry:
    """Centre (pixels) and radius (pixels) of the circular fundus field."""
    cy: float
    cx: float
    radius: float
    fallback: bool           # True when the luminance mask was too small and the frame was used


@dataclass(frozen=True)
class IlluminationParams:
    severity: float
    hotspot_offset: float    # field radii from the field centre
    hotspot_angle: float
    alpha: float
    power: float
    peak_gain: float

    @property
    def neutral(self):
        return self.alpha == 0.0 and self.peak_gain == 1.0

    def hotspot(self):
        """Hotspot (x, y) in field-radius units."""
        return (self.hotspot_offset * math.cos(self.hotspot_angle),
                self.hotspot_offset * math.sin(self.hotspot_angle))


@dataclass(frozen=True)
class DefocusParams:
    severity: float
    sigma_max_px: float      # blur sigma at the field edge
    r_sharp: float           # field radii; inside it the image is untouched
    gamma: float

    @property
    def neutral(self):
        return self.sigma_max_px == 0.0


@dataclass(frozen=True)
class ChromaticParams:
    severity: float
    red_shift_px: float      # radial displacement at the field edge; positive means magnified
    blue_shift_px: float
    cubic: float             # share of the edge shift carried by an r^3 term
    centre_offset: float     # optical centre, field radii from the field centre
    centre_angle: float

    @property
    def neutral(self):
        return self.red_shift_px == 0.0 and self.blue_shift_px == 0.0


@dataclass(frozen=True)
class GlareSpot:
    x: float                 # field radii from the field centre
    y: float
    core_radius: float       # field radii, geometric mean of the two semi-axes
    aspect: float            # long axis over short axis
    angle: float
    halo_scale: float        # halo sd in core radii
    halo_amp: float


@dataclass(frozen=True)
class GlareParams:
    severity: float
    spots: tuple

    @property
    def neutral(self):
        return len(self.spots) == 0


@dataclass(frozen=True)
class OpticsParams:
    illumination: IlluminationParams
    defocus: DefocusParams
    chromatic: ChromaticParams
    glare: GlareParams

    @property
    def neutral(self):
        return all(getattr(self, name).neutral for name in EFFECTS)

    def to_dict(self):
        return {"version": OPTICS_VERSION, "order": list(EFFECTS), **asdict(self)}


def _uniform(rng, bounds):
    return float(rng.uniform(bounds[0], bounds[1]))


def _effect_severities(severity, rng):
    if severity is None:
        return tuple(float(s) for s in rng.uniform(0.0, 1.0, size=len(EFFECTS)))
    if isinstance(severity, bool) or not isinstance(severity, (int, float, np.floating)):
        raise TypeError("severity must be a float in [0, 1] or None, got %r" % (severity,))
    if not 0.0 <= float(severity) <= 1.0:
        raise ValueError("severity must lie in [0, 1], got %r" % (severity,))
    return (float(severity),) * len(EFFECTS)


def _sample_illumination(s, rng):
    angle = _uniform(rng, (0.0, 2 * math.pi))
    return IlluminationParams(
        severity=s,
        hotspot_offset=s * _uniform(rng, HOTSPOT_OFFSET),
        hotspot_angle=angle,
        alpha=s * _uniform(rng, FALLOFF_ALPHA),
        power=_uniform(rng, FALLOFF_POWER),
        peak_gain=1.0 + s * _uniform(rng, PEAK_GAIN_EXTRA),
    )


def _sample_defocus(s, rng):
    return DefocusParams(
        severity=s,
        sigma_max_px=s * _uniform(rng, DEFOCUS_SIGMA_PX),
        r_sharp=1.0 - s * _uniform(rng, DEFOCUS_SHARP_SHRINK),
        gamma=_uniform(rng, DEFOCUS_GAMMA),
    )


def _sample_chromatic(s, rng):
    sign = 1.0 if rng.random() < 0.5 else -1.0
    # Adding 0.0 turns the -0.0 that severity 0 can produce into a plain 0.0.
    return ChromaticParams(
        severity=s,
        red_shift_px=sign * s * _uniform(rng, CA_EDGE_SHIFT_PX) + 0.0,
        blue_shift_px=-sign * s * _uniform(rng, CA_EDGE_SHIFT_PX) + 0.0,
        cubic=_uniform(rng, CA_CUBIC),
        centre_offset=_uniform(rng, CA_CENTRE_OFFSET),
        centre_angle=_uniform(rng, (0.0, 2 * math.pi)),
    )


def _sample_spot(s, rng, hotspot):
    """Centre near the hotspot, because the reflection comes from the flash. The
    first of a fixed set of candidates inside the allowed disc is taken; if none
    is inside, the first is pulled in to the disc edge."""
    cand = rng.normal(0.0, GLARE_SPREAD, size=(GLARE_CANDIDATES, 2)) + np.asarray(hotspot)
    dist = np.hypot(cand[:, 0], cand[:, 1])
    inside = dist <= GLARE_MAX_RADIUS
    centre = cand[int(np.argmax(inside))] if inside.any() else cand[0] * GLARE_MAX_RADIUS / dist[0]
    return GlareSpot(
        x=float(centre[0]),
        y=float(centre[1]),
        core_radius=s * _uniform(rng, GLARE_CORE_RADIUS),
        aspect=_uniform(rng, GLARE_ASPECT),
        angle=_uniform(rng, (0.0, math.pi)),
        halo_scale=_uniform(rng, GLARE_HALO_SCALE),
        halo_amp=s * _uniform(rng, GLARE_HALO_AMP),
    )


def _sample_glare(s, rng, illumination):
    k = int(rng.integers(1, GLARE_MAX_SPOTS + 1))
    count = math.ceil(s * k - 1e-9)          # the epsilon stops 0.6 * 5 = 3.0000000000000004 becoming 4
    spots = tuple(_sample_spot(s, rng, illumination.hotspot()) for _ in range(GLARE_MAX_SPOTS))
    return GlareParams(severity=s, spots=spots[:count])


def sample_params(severity=None, rng=None):
    """Draw one image's parameters. severity in [0, 1] applies to all four effects;
    None draws a separate uniform severity per effect. Every effect makes the same
    draws at every severity, so one seed gives the same geometry (angles, shapes)
    at every severity and only the magnitudes change."""
    rng = np.random.default_rng() if rng is None else rng
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    s_ill, s_def, s_ca, s_gl = _effect_severities(severity, rng)
    illumination = _sample_illumination(s_ill, rng)
    return OpticsParams(
        illumination=illumination,
        defocus=_sample_defocus(s_def, rng),
        chromatic=_sample_chromatic(s_ca, rng),
        glare=_sample_glare(s_gl, rng, illumination),
    )


def _as_batch(img, params):
    """Validate and return (B,3,H,W) tensor, tuple of params, whether input was single."""
    if not isinstance(img, torch.Tensor) or not img.is_floating_point():
        raise TypeError("img must be a floating point torch.Tensor")
    if img.dim() == 3:
        if not isinstance(params, OpticsParams):
            raise TypeError("a single (3,H,W) image takes one OpticsParams")
        x, plist, single = img.unsqueeze(0), (params,), True
    elif img.dim() == 4:
        if isinstance(params, OpticsParams) or len(params) != img.shape[0]:
            raise ValueError("a (B,3,H,W) batch takes a sequence of B OpticsParams, one per image")
        if not all(isinstance(p, OpticsParams) for p in params):
            raise TypeError("every element of params must be an OpticsParams")
        x, plist, single = img, tuple(params), False
    else:
        raise ValueError("img must have shape (3,H,W) or (B,3,H,W), got %s" % (tuple(img.shape),))
    if x.shape[1] != 3:
        raise ValueError("img must have 3 channels, got %d" % x.shape[1])
    if min(x.shape[-2:]) < MIN_SIDE:
        raise ValueError("img must be at least %d px on each side" % MIN_SIDE)
    if not bool(((x >= 0) & (x <= 1)).all()):
        raise ValueError("img values must lie in [0, 1] (NaN is rejected too)")
    return x, plist, single


def _geometries(x):
    """One FieldGeometry per image: centroid and sqrt(area / pi) of the pixels
    above the luma threshold. Row and column counts are exact integers, so the
    sums are done in float64 on the CPU and the answer does not depend on the
    device. Dark holes inside the field (very dark vessels) shrink the radius a
    little; a field cut off by the frame edge is underestimated."""
    _, _, h, w = x.shape
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    mask = (luma > FIELD_THRESHOLD).to(torch.float32)
    rows = mask.sum(dim=2).cpu().double()
    cols = mask.sum(dim=1).cpu().double()
    area = rows.sum(dim=1)
    cy = (rows * torch.arange(h, dtype=torch.float64)).sum(dim=1) / area.clamp(min=1.0)
    cx = (cols * torch.arange(w, dtype=torch.float64)).sum(dim=1) / area.clamp(min=1.0)
    out = []
    for a, y, xx in zip(area.tolist(), cy.tolist(), cx.tolist()):
        if a < MIN_FIELD_FRACTION * h * w:
            out.append(FieldGeometry((h - 1) / 2.0, (w - 1) / 2.0, min(h, w) / 2.0, True))
        else:
            out.append(FieldGeometry(y, xx, math.sqrt(a / math.pi), False))
    return tuple(out)


def field_geometry(img):
    """FieldGeometry of a (3,H,W) image, or a tuple of them for (B,3,H,W)."""
    batch = img.unsqueeze(0) if img.dim() == 3 else img
    geoms = _geometries(batch)
    return geoms[0] if img.dim() == 3 else geoms


def field_to_pixel(geometry, x, y):
    """Field-radius coordinates to pixel (x, y)."""
    return geometry.cx + x * geometry.radius, geometry.cy + y * geometry.radius


def _pixel_grid(x):
    h, w = x.shape[-2:]
    ys = torch.arange(h, dtype=x.dtype, device=x.device)
    xs = torch.arange(w, dtype=x.dtype, device=x.device)
    return torch.meshgrid(ys, xs, indexing="ij")


def _illumination(x, plist, geoms, yy, xx):
    """gain = peak_gain * exp(-alpha * (d / R)^p), d from the hotspot. A gain, so
    the black surround stays black."""
    gains = []
    for p, g in zip(plist, geoms):
        hx, hy = field_to_pixel(g, *p.hotspot())
        d = torch.sqrt((yy - hy) ** 2 + (xx - hx) ** 2) / g.radius
        gains.append(p.peak_gain * torch.exp(-p.alpha * d.pow(p.power)))
    return x * torch.stack(gains).unsqueeze(1)


def _sigma_map(p, g, yy, xx):
    r = torch.sqrt((yy - g.cy) ** 2 + (xx - g.cx) ** 2) / g.radius
    t = ((r - p.r_sharp) / max(1.0 - p.r_sharp, 1e-6)).clamp(0.0, 1.0)
    return p.sigma_max_px * t.pow(p.gamma)


def _hat(sigma, centre):
    return (1.0 - (sigma - centre).abs() / DEFOCUS_STEP_PX).clamp(min=0.0)


def _defocus(x, plist, geoms, yy, xx):
    """Spatially varying Gaussian blur, by linear interpolation across a ladder
    of absolute sigmas 0, step, 2 step, ... Level 0 is the image itself. The
    hat weights sum to 1 at every pixel, and where sigma is 0 only level 0 has
    weight, so those pixels come out bit-identical. One blurred copy is held at
    a time. The ladder is absolute, so a batch gives the same answer per image
    as single calls (extra levels carry exactly zero weight)."""
    sigma = torch.stack([_sigma_map(p, g, yy, xx) for p, g in zip(plist, geoms)]).unsqueeze(1)
    levels = math.ceil(max(p.sigma_max_px for p in plist) / DEFOCUS_STEP_PX - 1e-9)
    out = _hat(sigma, 0.0) * x
    for level in range(1, levels + 1):
        s = level * DEFOCUS_STEP_PX
        k = 2 * math.ceil(3.0 * s) + 1
        out = out + _hat(sigma, s) * gaussian_blur(x, [k, k], [s, s])
    return out


def _chromatic(x, plist, geoms, yy, xx):
    """Radial resampling of red and blue about the optical centre. The shift at
    distance r is edge_shift * ((1 - c) r/R + c (r/R)^3), exact at r = R.
    Written as a scale on the offset vector, so there is no division by r."""
    h, w = yy.shape
    grids = {0: [], 2: []}
    for p, g in zip(plist, geoms):
        ox, oy = field_to_pixel(g, p.centre_offset * math.cos(p.centre_angle),
                                p.centre_offset * math.sin(p.centre_angle))
        vy, vx = yy - oy, xx - ox
        r2 = (vy * vy + vx * vx) / (g.radius * g.radius)
        for channel, shift in ((0, p.red_shift_px), (2, p.blue_shift_px)):
            k = (shift / g.radius) * ((1.0 - p.cubic) + p.cubic * r2)
            sx, sy = xx - k * vx, yy - k * vy
            grids[channel].append(torch.stack((2.0 * sx / (w - 1) - 1.0, 2.0 * sy / (h - 1) - 1.0), dim=-1))

    def resample(channel):
        return F.grid_sample(x[:, channel:channel + 1], torch.stack(grids[channel]),
                             mode="bilinear", padding_mode="border", align_corners=True)

    return torch.cat((resample(0), x[:, 1:2], resample(2)), dim=1)


def _glare_transmission(p, g, yy, xx):
    """Product of (1 - a) over the spots, where each spot's a is a screen blend
    of a saturated super-Gaussian core and a Gaussian halo, on elliptical
    coordinates rotated by the spot angle."""
    keep = torch.ones_like(yy)
    for spot in p.spots:
        cx, cy = field_to_pixel(g, spot.x, spot.y)
        dx, dy = xx - cx, yy - cy
        cos_a, sin_a = math.cos(spot.angle), math.sin(spot.angle)
        rc = max(spot.core_radius * g.radius, GLARE_MIN_CORE_PX)
        long_ax, short_ax = rc * math.sqrt(spot.aspect), rc / math.sqrt(spot.aspect)
        u = (dx * cos_a + dy * sin_a) / long_ax
        v = (dy * cos_a - dx * sin_a) / short_ax
        rho2 = u * u + v * v
        core = (GLARE_CORE_GAIN * torch.exp(-rho2.pow(GLARE_SUPER_ORDER))).clamp(max=1.0)
        halo = spot.halo_amp * torch.exp(-0.5 * rho2 / (spot.halo_scale ** 2))
        keep = keep * (1.0 - core) * (1.0 - halo)
    return keep


def _glare(x, plist, geoms, yy, xx):
    """Screen blend, out = 1 - (1 - img)(1 - a). Where a core reaches 1, the
    output is exactly 1.0 in every channel, whatever lay underneath."""
    keep = torch.stack([_glare_transmission(p, g, yy, xx) for p, g in zip(plist, geoms)]).unsqueeze(1)
    return 1.0 - (1.0 - x) * keep


_IMPL = {
    "illumination": _illumination,
    "defocus": _defocus,
    "chromatic": _chromatic,
    "glare": _glare,
}


def _run_effect(name, x, plist, geoms, yy, xx):
    """Apply one effect to the images whose parameters for it are not neutral.
    Neutral images are passed through untouched, so they stay bit-exact."""
    sub = [getattr(p, name) for p in plist]
    active = [i for i, p in enumerate(sub) if not p.neutral]
    if not active:
        return x
    if len(active) == len(sub):
        return _IMPL[name](x, sub, geoms, yy, xx)
    idx = torch.tensor(active, device=x.device)
    done = _IMPL[name](x.index_select(0, idx), [sub[i] for i in active], [geoms[i] for i in active], yy, xx)
    return x.index_copy(0, idx, done)


def _apply(img, params, effects):
    x, plist, single = _as_batch(img, params)
    geoms = _geometries(x)
    yy, xx = _pixel_grid(x)
    for name in effects:
        x = _run_effect(name, x, plist, geoms, yy, xx)
    out = x.clamp(0.0, 1.0)              # a new tensor even when nothing ran: the input is never returned
    return out[0] if single else out


def apply_optics(img, params):
    """All four effects in light order, then a single clip to [0, 1]. img is
    (3,H,W) with one OpticsParams, or (B,3,H,W) with a sequence of B. The field
    geometry is estimated from img itself."""
    return _apply(img, params, EFFECTS)


def apply_illumination(img, params):
    """Only the uneven illumination, clipped to [0, 1]."""
    return _apply(img, params, ("illumination",))


def apply_defocus(img, params):
    """Only the spatially varying defocus, clipped to [0, 1]."""
    return _apply(img, params, ("defocus",))


def apply_chromatic_aberration(img, params):
    """Only the lateral chromatic aberration, clipped to [0, 1]."""
    return _apply(img, params, ("chromatic",))


def apply_glare(img, params):
    """Only the specular glare spots, clipped to [0, 1]."""
    return _apply(img, params, ("glare",))


def defocus_sigma_map(img, params):
    """Per-pixel blur sigma (pixels) that apply_defocus would use: (H,W), or (B,H,W)."""
    x, plist, single = _as_batch(img, params)
    geoms = _geometries(x)
    yy, xx = _pixel_grid(x)
    maps = torch.stack([_sigma_map(p.defocus, g, yy, xx) for p, g in zip(plist, geoms)])
    return maps[0] if single else maps


def degrade(img, severity=None, seed=None):
    """Sample parameters and apply them. Returns (out, params): one OpticsParams
    for a (3,H,W) image, a tuple of B for a (B,3,H,W) batch."""
    if not isinstance(img, torch.Tensor) or img.dim() not in (3, 4):
        raise ValueError("img must be a tensor of shape (3,H,W) or (B,3,H,W)")
    rng = np.random.default_rng(seed)
    if img.dim() == 3:
        params = sample_params(severity, rng)
        return apply_optics(img, params), params
    plist = tuple(sample_params(severity, rng) for _ in range(img.shape[0]))
    return apply_optics(img, plist), plist


__all__ = [
    "OPTICS_VERSION", "EFFECTS", "FieldGeometry", "IlluminationParams", "DefocusParams",
    "ChromaticParams", "GlareSpot", "GlareParams", "OpticsParams", "sample_params",
    "field_geometry", "field_to_pixel", "apply_optics", "apply_illumination", "apply_defocus",
    "apply_chromatic_aberration", "apply_glare", "defocus_sigma_map", "degrade",
]
