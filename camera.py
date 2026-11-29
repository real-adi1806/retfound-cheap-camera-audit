"""
Cheap-camera model for fundus photographs.

Five factors, applied in the order light meets them:
  optics      what non-mydriatic, handheld and smartphone fundus photos show
              before the sensor: a small or decentred pupil starving the
              periphery of light (vignetting), a colour cast from the flash
              spectrum or white balance, veiling haze from scattered flash
              light (contrast loss, lifted blacks), and a soft, partly
              transparent reflex arc near the field edge from the cornea or a
              condensing lens.
  blur        defocus, as a Gaussian point spread function
  resolution  fewer sensor pixels (box downsample)
  noise       Poisson shot noise plus Gaussian read noise, at the sensor grid
  jpeg        lossy compression, at the sensor grid
The image then goes back to its native grid, so every condition meets the same
model preprocessing.

Sources for the artefact list (cited in README.md): Shen et al., arXiv:2005.05594
(degradation model: light transmission disturbance, blurring, artefacts); Iqbal,
Int J Retina Vitreous 2021;7:44 (condensing-lens glare, room-light reflections,
focus); Wintergerst et al., JMIR mHealth uHealth 2020;8(7):e17480 (more reflex
artefacts and less sharpness than a desktop camera, glare rising toward the
periphery). Vignetting from a small pupil is physical reasoning, not a number
taken from those papers.

A condition is either a TIER name ("severe": every factor at its severe value)
or "factor@level" ("blur@severe": blur alone at the value the severe tier uses).
"""

import hashlib
import io

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SEED = 20261031

# Bump this whenever a step's code changes, so cached embeddings made with the
# old camera are never silently reused (the cache manifest includes it).
CAMERA_VERSION = "v2.1-optics-blur-res-noise-jpeg"

# ---------------------------------------------------------------------------
# DEGRADATION PARAMETERS. One dict, edit here and nowhere else.
#   haze      : peak blend of the scattered-light veil (0 none, 1 all veil)
#   vignette  : fractional light loss at the field edge from a small pupil
#   reflex    : peak opacity of the reflex arc near the field edge
#   cast      : colour-cast gain amplitude (0.06 means channels move up to 6%)
#   blur_sigma: Gaussian PSF sigma in pixels at the native 512 px size
#   down      : sensor resolution divisor (2.0 means half the pixels per side)
#   photons   : expected photon count at full white, per channel (shot noise)
#   read_sd   : Gaussian read noise, as a fraction of full scale
#   jpeg_q    : JPEG quality
# The encoder resizes 512 px to 256 px before it sees anything, so blur below
# about 1 px and a divisor below 2 are mostly absorbed by that resize. Mild is
# meant to be mild; the steps are sized so each tier is visibly worse.
# `clean` is None on purpose: it must be the exact identity.
# ---------------------------------------------------------------------------
TIERS = ["clean", "mild", "moderate", "severe", "extreme"]
TIER_PARAMS = {
    "clean": None,
    "mild": dict(haze=0.08, vignette=0.15, reflex=0.18, cast=0.03, blur_sigma=1.0,
                 down=1.5, photons=4000, read_sd=0.003, jpeg_q=88),
    "moderate": dict(haze=0.15, vignette=0.28, reflex=0.30, cast=0.05, blur_sigma=1.5,
                     down=2.0, photons=1500, read_sd=0.005, jpeg_q=75),
    "severe": dict(haze=0.22, vignette=0.40, reflex=0.42, cast=0.08, blur_sigma=2.0,
                   down=2.5, photons=600, read_sd=0.007, jpeg_q=60),
    # Tuned by eye on real photos: the disc and the main arcades must survive.
    # A first pass at photons=40, jpeg_q=25 left no vessels at all.
    "extreme": dict(haze=0.28, vignette=0.52, reflex=0.55, cast=0.11, blur_sigma=2.6,
                    down=3.0, photons=300, read_sd=0.010, jpeg_q=45),
}

# factor -> the TIER_PARAMS keys it owns. Order is camera order.
FACTORS = {
    "optics": ("haze", "vignette", "reflex", "cast"),
    "blur": ("blur_sigma",),
    "resolution": ("down",),
    "noise": ("photons", "read_sd"),
    "jpeg": ("jpeg_q",),
}
REFLEX_COLOUR = np.array([0.96, 0.98, 1.0], np.float32)    # white LED flash, faintly cool


def condition_params(cond):
    """Parameters for a condition, or None for the identity."""
    if "@" not in cond:
        p = TIER_PARAMS[cond]
        return None if p is None else dict(p)
    factor, level = cond.split("@")
    base = TIER_PARAMS[level]
    if base is None:
        raise ValueError("a single-factor condition needs a degraded level, not %r" % level)
    return {k: base[k] for k in FACTORS[factor]}


def condition_level(cond):
    return cond.split("@")[-1]


def ablation_conditions(levels):
    return ["%s@%s" % (f, lv) for f in FACTORS for lv in levels]


def factor_rng(pid, eye, factor, level):
    """Deterministic per (patient, eye, factor, level). Keyed by factor rather than
    condition, so optics@severe draws the same reflex and cast as the severe tier."""
    h = hashlib.sha256(("%s|%s|%s|%s|%d" % (pid, eye, factor, level, SEED)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ===========================================================================
# Geometry of the circular fundus field
# ===========================================================================
def fundus_geometry(img):
    """(soft mask, centre y, centre x, radius) of the fundus field. Optical
    artefacts are placed relative to this circle, not to the square frame."""
    gray = img.astype(np.float32).mean(axis=2)
    h, w = gray.shape
    m = ndi.binary_opening(gray > 20, iterations=2)
    lab, n = ndi.label(m)
    if n:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_fill_holes(m)
    if m.mean() < 0.05:                       # near-black image: fall back to a centred disc
        yy, xx = np.mgrid[:h, :w]
        m = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
    radius = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2.0
    soft = ndi.gaussian_filter(ndi.binary_erosion(m, iterations=3).astype(np.float32), 2.0)
    return soft, float(cy), float(cx), float(radius)


def _smoothstep(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ===========================================================================
# The five steps. degrade() looks each one up by name at call time, which is
# what lets the tests confirm a single-factor condition runs only its own step.
# ===========================================================================
def optics(x, geom, rng, haze, vignette, reflex, cast):
    """float HxWx3 in [0,1] -> same. Order follows the light: illumination
    (vignetting, cast), then scatter that veils the image, then the reflex that
    sits on top of it."""
    soft, cy, cx, rad = geom
    h, w = soft.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    # Vignetting: a small pupil admits a narrow illumination cone and the edge of
    # the field goes dark. Decentred slightly because handheld alignment is rough.
    t = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0, 0.12) * rad
    rho = np.hypot(yy - (cy + off * np.sin(t)), xx - (cx + off * np.cos(t))) / rad
    x = x * (1.0 - vignette * _smoothstep(0.35, 1.0, rho))[..., None]

    # Colour cast: channel gains along a random direction orthogonal to grey,
    # so overall brightness stays put and only the hue shifts. Highlights already
    # clipped in the source (the optic disc) are spared, as a camera's own
    # processing keeps them near neutral; without this the disc turned lilac.
    t = rng.uniform(0, 2 * np.pi)
    u = (np.cos(t) * np.array([1, -1, 0]) / np.sqrt(2)
         + np.sin(t) * np.array([1, 1, -2]) / np.sqrt(6)).astype(np.float32)
    keep = 1.0 - _smoothstep(0.85, 1.0, x.max(axis=2))
    x = x * (1.0 + cast * keep[..., None] * u[None, None, :])

    # Haze: scattered flash light adds a veil. Contrast falls and dark vessels
    # lift toward the veil. Scatter is uneven, so the veil has a gentle gradient.
    t = rng.uniform(0, 2 * np.pi)
    grad = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / rad
    hmap = np.clip(haze * (1.0 + 0.35 * grad), 0.0, 0.95) * soft
    mean_c = (x * soft[..., None]).sum(axis=(0, 1)) / max(float(soft.sum()), 1.0)
    veil = mean_c + 0.4 * (1.0 - mean_c)
    x = x * (1.0 - hmap[..., None]) + hmap[..., None] * veil[None, None, :]

    # Reflex: a soft crescent near the field edge. Screen blend keeps it partly
    # transparent, so vessels under it dim but do not vanish.
    phi0 = rng.uniform(-np.pi, np.pi)
    half = np.deg2rad(rng.uniform(25, 55))
    rc = rng.uniform(0.80, 0.90) * rad
    sd = rng.uniform(0.025, 0.045) * rad
    r = np.hypot(yy - cy, xx - cx)
    dphi = np.angle(np.exp(1j * (np.arctan2(yy - cy, xx - cx) - phi0)))
    along = np.clip(1.0 - (dphi / half) ** 2, 0.0, None)
    across = np.exp(-0.5 * ((r - rc) / sd) ** 2) + 0.35 * np.exp(-0.5 * ((r - rc) / (3 * sd)) ** 2)
    a = (reflex * along * np.clip(across, 0.0, 1.0) * soft).astype(np.float32)
    x = 1.0 - (1.0 - np.clip(x, 0.0, 1.0)) * (1.0 - a[..., None] * REFLEX_COLOUR[None, None, :])
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def blur(x, sigma):
    return ndi.gaussian_filter(x, sigma=(sigma, sigma, 0))


def downsample(u8, down):
    h, w = u8.shape[:2]
    lo = Image.fromarray(u8).resize((max(8, round(w / down)), max(8, round(h / down))), Image.BOX)
    return np.asarray(lo)


def sensor_noise(x, rng, photons, read_sd):
    """Shot noise: photon count at full white, sample, scale back. Then read noise."""
    x = rng.poisson(np.clip(x, 0.0, 1.0) * photons).astype(np.float32) / photons
    return x + rng.normal(0.0, read_sd, x.shape).astype(np.float32)


def jpeg(u8, quality):
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)


def degrade(img, pid, eye, cond):
    """uint8 HxWx3 in, uint8 HxWx3 out at the SAME size. Steps whose parameters
    the condition does not carry are skipped entirely, not run at a null value."""
    p = condition_params(cond)
    if p is None:
        return img.copy()                       # exact identity
    level = condition_level(cond)
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    if "haze" in p:
        x = optics(x, fundus_geometry(img), factor_rng(pid, eye, "optics", level),
                   **{k: p[k] for k in FACTORS["optics"]})
    if "blur_sigma" in p:
        x = blur(x, p["blur_sigma"])
    u8 = to_uint8(x)
    if "down" in p:
        u8 = downsample(u8, p["down"])
    if "photons" in p:
        u8 = to_uint8(sensor_noise(u8.astype(np.float32) / 255.0,
                                   factor_rng(pid, eye, "noise", level), p["photons"], p["read_sd"]))
    if "jpeg_q" in p:
        u8 = jpeg(u8, p["jpeg_q"])
    if u8.shape[:2] != (h, w):
        u8 = np.asarray(Image.fromarray(u8).resize((w, h), Image.BICUBIC))
    return u8


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
