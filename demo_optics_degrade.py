"""
Demo and checks for optics_degrade.py.

    .venv/bin/python demo_optics_degrade.py                  # synthetic fundus, random seed
    .venv/bin/python demo_optics_degrade.py --seed 7         # reproducible
    .venv/bin/python demo_optics_degrade.py --severity 1.0   # fix the severity
    .venv/bin/python demo_optics_degrade.py IMAGE.png        # your own image, padded square, 512 px
    .venv/bin/python demo_optics_degrade.py --bench          # also time CPU and MPS

Writes optics_demo_out/optics_demo_seed<SEED>.png (original | illumination |
chromatic aberration | defocus | glare | all four, with a second row of 4x
nearest-neighbour zooms of one peripheral region) and the matching .json of the
parameters actually applied. Then runs the checks and exits 1 if any fails.

Without a path the image is a procedural fundus: an orange-red disc on black,
darker toward the rim, an off-centre yellowish optic disc, a darker macula,
branching vessel trees, fine background texture, and four small peripheral
clusters of bright dots and thin dark lines that exist only so chromatic fringes
and peripheral blur have something sharp to act on. It is a test pattern, not
anatomy.
"""

import argparse
import json
from dataclasses import asdict
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import optics_degrade as od

SIZE = 512
FUNDUS_SEED = 20261102
OUT_DIR = Path(__file__).resolve().parent / "optics_demo_out"
CROP = 128
ZOOM = 4
SS = 4                      # supersampling for anti-aliased drawing
GAP = 8
LABEL_H = 58
MPS_TOL = 1e-4              # float32 kernels on two backends; judgement, the observed value is printed
BATCH_TOL = 1e-6
CLUSTER_ANGLES = (45, 135, 225, 315)
CLUSTER_RADIUS = 0.80


def _grow_tree(rng, start, angle, width, target, centre, radius):
    """Random-walk vessel tree: each step turns a little toward its target
    direction plus noise, thins slowly, and sometimes sprouts a branch."""
    segments, stack = [], [(start[0], start[1], angle, width, target, 0)]
    while stack:
        x, y, a, w, tgt, depth = stack.pop()
        for _ in range(220):
            a += 0.05 * ((tgt - a + math.pi) % (2 * math.pi) - math.pi) + rng.normal(0.0, 0.10)
            nx, ny = x + 4.0 * math.cos(a), y + 4.0 * math.sin(a)
            if math.hypot(nx - centre[0], ny - centre[1]) > 0.99 * radius or w < 0.6:
                break
            segments.append((x, y, nx, ny, w))
            x, y, w = nx, ny, w * 0.988
            if depth < 5 and rng.random() < 0.06:
                side = 1.0 if rng.random() < 0.5 else -1.0
                child = a + side * rng.uniform(0.5, 1.0)
                stack.append((x, y, child, w * 0.72, child + side * rng.uniform(0.0, 0.5), depth + 1))
    return segments


def _draw_mask(size, segments=(), dots=()):
    """Anti-aliased coverage mask in [0, 1] from line segments and dots."""
    canvas = Image.new("L", (size * SS, size * SS), 0)
    draw = ImageDraw.Draw(canvas)
    for x0, y0, x1, y1, w in segments:
        r = max(w * SS / 2.0, 0.5 * SS)
        draw.line([(x0 * SS, y0 * SS), (x1 * SS, y1 * SS)], fill=255, width=max(1, round(2 * r)))
        draw.ellipse([x1 * SS - r, y1 * SS - r, x1 * SS + r, y1 * SS + r], fill=255)
    for x, y, r in dots:
        draw.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=255)
    return np.asarray(canvas.resize((size, size), Image.BOX), np.float32) / 255.0


def _noise(rng, size, sigma):
    n = ndi.gaussian_filter(rng.normal(size=(size, size)), sigma)
    return (n / n.std()).astype(np.float32)


def synthetic_fundus(size=SIZE, seed=FUNDUS_SEED):
    """float32 HxWx3 in [0, 1]."""
    rng = np.random.default_rng(seed)
    c, radius = (size - 1) / 2.0, 0.46 * size
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    r = np.hypot(yy - c, xx - c) / radius
    field = np.clip((1.0 - r) * radius + 0.5, 0.0, 1.0)

    shade = 1.0 - 0.5 * np.clip(r, 0, 1) ** 2.4
    texture = 1.0 + 0.07 * _noise(rng, size, 1.0) + 0.05 * _noise(rng, size, 6.0)
    img = np.array([0.86, 0.42, 0.18], np.float32) * (shade * texture)[..., None]

    fov = (c - 0.04 * radius, c + 0.03 * radius)
    d2 = ((xx - fov[0]) ** 2 + (yy - fov[1]) ** 2) / (0.11 * radius) ** 2
    img *= 1.0 - np.array([0.30, 0.42, 0.35], np.float32) * np.exp(-0.5 * d2)[..., None]

    disc, rd = (c + 0.40 * radius, c - 0.03 * radius), 0.085 * radius
    dd = np.hypot(xx - disc[0], yy - disc[1])
    m_disc = np.clip((rd - dd) / 1.5 + 0.5, 0.0, 1.0)[..., None]
    cup = np.exp(-0.5 * (dd / (0.45 * rd)) ** 2)[..., None]
    disc_col = np.array([0.96, 0.80, 0.50], np.float32) * (1 - cup) + np.array([0.99, 0.93, 0.76]) * cup
    img = img * (1 - m_disc) + m_disc * disc_col

    starts = [(-1.75, -2.95), (1.75, 2.95), (-0.55, -0.25), (0.55, 0.25), (-1.25, -1.0), (1.25, 1.0)]
    veins, arteries = [], []
    for angle, target in starts:
        veins += _grow_tree(rng, disc, angle, 3.4, target, (c, c), radius)
        arteries += _grow_tree(rng, disc, angle + 0.15, 2.5, target + 0.1, (c, c), radius)
    img *= 1.0 - np.array([0.50, 0.72, 0.62], np.float32) * _draw_mask(size, veins)[..., None]
    img *= 1.0 - np.array([0.28, 0.55, 0.45], np.float32) * _draw_mask(size, arteries)[..., None]

    dots, lines = [], []
    for deg in CLUSTER_ANGLES:
        px, py = cluster_centre(deg, c, radius)
        for _ in range(6):
            dots.append((px + rng.uniform(-14, 14), py + rng.uniform(-14, 14), rng.uniform(1.0, 1.9)))
        for _ in range(2):
            x0, y0, t = px + rng.uniform(-18, 8), py + rng.uniform(-18, 18), rng.uniform(0, math.pi)
            lines.append((x0, y0, x0 + 20 * math.cos(t), y0 + 20 * math.sin(t), 1.0))
    m_dots = _draw_mask(size, dots=dots)[..., None]
    img = img * (1 - m_dots) + m_dots * np.array([0.98, 0.92, 0.64], np.float32)
    img *= 1.0 - np.array([0.55, 0.70, 0.60], np.float32) * _draw_mask(size, lines)[..., None]

    return np.clip(img * field[..., None], 0.0, 1.0).astype(np.float32)


def cluster_centre(deg, c=(SIZE - 1) / 2.0, radius=0.46 * SIZE):
    a = math.radians(deg)
    return c + CLUSTER_RADIUS * radius * math.cos(a), c + CLUSTER_RADIUS * radius * math.sin(a)


def load_image(path):
    """Pad to square with black, resize to 512, float32 HxWx3 in [0, 1]."""
    im = Image.open(path).convert("RGB")
    side = max(im.size)
    square = Image.new("RGB", (side, side))
    square.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
    return np.asarray(square.resize((SIZE, SIZE), Image.LANCZOS), np.float32) / 255.0


def to_tensor(arr):
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def to_u8(t):
    return (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def panel_labels(p, seed, source, geom):
    il, de, ca, gl = p.illumination, p.defocus, p.chromatic, p.glare
    cores = ", ".join("%.1f" % (s.core_radius * geom.radius) for s in gl.spots) or "none"
    return [
        ("original (%s)" % source, "seed %d" % seed),
        ("illumination only", "hotspot %.2fR at %.0f deg, alpha %.2f, p %.2f, peak %.2f"
         % (il.hotspot_offset, math.degrees(il.hotspot_angle), il.alpha, il.power, il.peak_gain)),
        ("chromatic aberration only", "edge shift red %+.2f px, blue %+.2f px, cubic %.2f"
         % (ca.red_shift_px, ca.blue_shift_px, ca.cubic)),
        ("defocus only", "sigma %.2f px at rim, sharp inside %.2fR, gamma %.2f"
         % (de.sigma_max_px, de.r_sharp, de.gamma)),
        ("glare only", "%d spot(s), core radius about %s px" % (len(gl.spots), cores)),
        ("all four, light order", "severity: illum %.2f, defocus %.2f, CA %.2f, glare %.2f"
         % (il.severity, de.severity, ca.severity, gl.severity)),
    ]


def save_figure(panels, labels, crop_xy, path):
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    n = len(panels)
    width = n * SIZE + (n + 1) * GAP
    height = 2 * (LABEL_H + SIZE) + 3 * GAP
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    x0, y0 = int(crop_xy[0]) - CROP // 2, int(crop_xy[1]) - CROP // 2
    for i, (img, (title, detail)) in enumerate(zip(panels, labels)):
        left = GAP + i * (SIZE + GAP)
        top = GAP + LABEL_H
        draw.text((left, GAP + 4), title, fill=(240, 240, 240), font=font)
        draw.text((left, GAP + 30), detail, fill=(190, 190, 190), font=small)
        sheet.paste(Image.fromarray(img), (left, top))
        draw.rectangle([left + x0, top + y0, left + x0 + CROP, top + y0 + CROP], outline=(255, 220, 0), width=2)
        zoom = Image.fromarray(img[y0:y0 + CROP, x0:x0 + CROP]).resize((CROP * ZOOM, CROP * ZOOM), Image.NEAREST)
        ztop = top + SIZE + GAP + LABEL_H
        draw.text((left, ztop - LABEL_H + 18), "x%d nearest zoom of the yellow box" % ZOOM,
                  fill=(190, 190, 190), font=small)
        sheet.paste(zoom, (left, ztop))
    sheet.save(path)


def pick_crop(params):
    """The peripheral cluster 90 degrees round from the hotspot: lit, and clear of most glare."""
    want = math.degrees(params.illumination.hotspot_angle) + 90.0
    deg = min(CLUSTER_ANGLES, key=lambda a: abs((a - want + 180.0) % 360.0 - 180.0))
    return cluster_centre(deg)


# Checks. Each returns a detail string and raises AssertionError on failure.

def check_shape_range(img, seed):
    p = od.sample_params(None, np.random.default_rng(seed))
    out = od.apply_optics(img, p)
    assert out.shape == img.shape and out.dtype == torch.float32, (out.shape, out.dtype)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0, (float(out.min()), float(out.max()))
    batch = od.apply_optics(torch.stack([img, img]), [p, p])
    assert batch.shape == (2, 3, SIZE, SIZE)
    return "shape %s float32, range [%.3f, %.3f]" % (tuple(out.shape), float(out.min()), float(out.max()))


def check_identity(img, seed):
    fns = (od.apply_optics, od.apply_illumination, od.apply_defocus, od.apply_chromatic_aberration, od.apply_glare)
    for s in range(seed, seed + 5):
        out, p = od.degrade(img, severity=0.0, seed=s)
        assert p.neutral and torch.equal(out, img), "degrade at severity 0 changed pixels (seed %d)" % s
        assert all(torch.equal(f(img, p), img) for f in fns), "a single effect changed pixels at severity 0"
    return "5 seeds x (pipeline + 4 single effects) bit-identical"


def check_seed(img, seed):
    a, pa = od.degrade(img, seed=seed)
    b, pb = od.degrade(img, seed=seed)
    c, _ = od.degrade(img, seed=seed + 1)
    assert pa == pb and torch.equal(a, b), "same seed gave different output"
    assert not torch.equal(a, c), "a different seed gave the same output"
    return "same seed bit-identical (params and pixels); next seed differs"


def check_each_effect(img, p1):
    fns = {"illumination": od.apply_illumination, "defocus": od.apply_defocus,
           "chromatic": od.apply_chromatic_aberration, "glare": od.apply_glare}
    diffs = {k: float((f(img, p1) - img).abs().mean()) for k, f in fns.items()}
    assert all(d > 0 for d in diffs.values()), diffs
    return "mean |change| at severity 1: " + ", ".join("%s %.4f" % kv for kv in diffs.items())


def check_ca_green(img, p1):
    out = od.apply_chromatic_aberration(img, p1)
    assert torch.equal(out[1], img[1]), "green channel changed"
    assert not torch.equal(out[0], img[0]) and not torch.equal(out[2], img[2]), "red or blue unchanged"
    return "green bit-identical; red max |change| %.3f, blue %.3f" % (
        float((out[0] - img[0]).abs().max()), float((out[2] - img[2]).abs().max()))


def check_defocus_sharp(img, p1):
    out = od.apply_defocus(img, p1)
    sigma = od.defocus_sigma_map(img, p1)
    g = od.field_geometry(img)
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    r = torch.sqrt((yy - g.cy) ** 2 + (xx - g.cx) ** 2) / g.radius
    sharp = sigma == 0
    assert bool((sharp == (r <= p1.defocus.r_sharp)).float().mean() > 0.999), "sigma = 0 region is not the sharp disc"
    assert torch.equal(out[:, sharp], img[:, sharp]), "pixels inside the sharp radius changed"
    rim = (sigma > 0.5 * p1.defocus.sigma_max_px) & (r < 1.0)
    assert float((out - img).abs()[:, rim].mean()) > 0, "rim not blurred"
    return "%d px inside r_sharp %.2fR bit-identical (exact, no tolerance); rim mean |change| %.4f" % (
        int(sharp.sum()), p1.defocus.r_sharp, float((out - img).abs()[:, rim].mean()))


def _half_means(t, g, angle):
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    dx, dy = xx - g.cx, yy - g.cy
    inside = torch.sqrt(dx ** 2 + dy ** 2) < 0.95 * g.radius
    side = dx * math.cos(angle) + dy * math.sin(angle)
    lum = t.mean(0)
    return float(lum[inside & (side > 0)].mean()), float(lum[inside & (side < 0)].mean())


def check_hotspot(img, p1):
    g = od.field_geometry(img)
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    flat = ((torch.sqrt((yy - g.cy) ** 2 + (xx - g.cx) ** 2) < g.radius).float() * 0.5).expand(3, -1, -1).contiguous()
    a = p1.illumination.hotspot_angle
    near, far = _half_means(od.apply_illumination(flat, p1), od.field_geometry(flat), a)
    assert near > far, ("flat field", near, far)
    on, of = _half_means(od.apply_illumination(img, p1), g, a)
    bn, bf = _half_means(img, g, a)
    assert on / bn > of / bf, ("fundus gain", on / bn, of / bf)
    return "flat field: hotspot half %.3f vs far half %.3f; fundus gain %.2f vs %.2f" % (near, far, on / bn, of / bf)


def check_glare_cores(img, p1):
    g = od.field_geometry(img)
    assert len(p1.glare.spots) > 0, "no spots at severity 1"
    for out in (od.apply_glare(img, p1), od.apply_optics(img, p1)):
        for s in p1.glare.spots:
            x, y = od.field_to_pixel(g, s.x, s.y)
            px = out[:, int(round(y)), int(round(x))]
            assert bool((px == 1.0).all()), ("core not white", s, px.tolist())
    return "%d spot centre(s) exactly 1.0 in R, G and B, glare alone and in the full pipeline" % len(p1.glare.spots)


def _batch_inputs(img, seed):
    imgs = torch.stack([img, img.flip(-1), img.flip(-2), img.transpose(-1, -2)])
    sevs = (None, 1.0, 0.0, 0.5)               # includes a neutral image, which takes the index_copy path
    return imgs, [od.sample_params(s, np.random.default_rng(seed + i)) for i, s in enumerate(sevs)]


def check_batch(img, seed):
    imgs, plist = _batch_inputs(img, seed)
    batch = od.apply_optics(imgs, plist)
    singles = torch.stack([od.apply_optics(imgs[i], plist[i]) for i in range(4)])
    diff = float((batch - singles).abs().max())
    assert diff <= BATCH_TOL, diff
    return "B=4 vs 4 single calls: %s (max |diff| %.2e)" % ("bit-identical" if diff == 0 else "within 1e-6", diff)


def check_mps(img, seed):
    if not torch.backends.mps.is_available():
        return "SKIP: MPS not available"
    imgs, plist = _batch_inputs(img, seed)
    cpu = od.apply_optics(imgs, plist)
    mps = od.apply_optics(imgs.to("mps"), plist).cpu()
    diff = float((cpu - mps).abs().max())
    assert diff <= MPS_TOL, diff
    return "MPS vs CPU on the B=4 batch: max |diff| %.2e (tolerance %.0e)" % (diff, MPS_TOL)


def run_checks(img, seed):
    p1 = od.sample_params(1.0, np.random.default_rng(seed))
    checks = [
        ("shape, dtype, [0,1] range", lambda: check_shape_range(img, seed)),
        ("bit-exact identity at severity 0", lambda: check_identity(img, seed)),
        ("same seed, same output", lambda: check_seed(img, seed)),
        ("each effect changes the image at severity 1", lambda: check_each_effect(img, p1)),
        ("CA leaves green bit-identical", lambda: check_ca_green(img, p1)),
        ("defocus leaves the sharp centre unchanged", lambda: check_defocus_sharp(img, p1)),
        ("hotspot side brighter than the far side", lambda: check_hotspot(img, p1)),
        ("glare cores reach 1.0 in all channels", lambda: check_glare_cores(img, p1)),
        ("batched B=4 equals four single calls", lambda: check_batch(img, seed)),
        ("MPS matches CPU", lambda: check_mps(img, seed)),
    ]
    failed = 0
    for name, fn in checks:
        try:
            print("PASS  %-46s %s" % (name, fn()))
        except AssertionError as e:
            failed += 1
            print("FAIL  %-46s %s" % (name, e))
    print("%d of %d checks passed" % (len(checks) - failed, len(checks)))
    return failed


def _time(fn, device, reps=5):
    def sync():
        if device == "mps":
            torch.mps.synchronize()
    fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench(img, seed):
    """Worst case: every image at severity 1, so the blur ladder is at its longest."""
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    plist = [od.sample_params(1.0, np.random.default_rng(seed + i)) for i in range(16)]
    for device in devices:
        one = img.to(device)
        batch = img.expand(16, -1, -1, -1).contiguous().to(device)
        t1 = _time(lambda: od.apply_optics(one, plist[0]), device)
        t16 = _time(lambda: od.apply_optics(batch, plist), device)
        print("bench %-4s 1 x 512: %.3f s   16 x 512: %.3f s (%.1f images/s), median of 5"
              % (device, t1, t16, 16 / t16))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="optional RGB image; default is a synthetic fundus")
    ap.add_argument("--seed", type=int, default=None, help="degradation seed (default: random, printed)")
    ap.add_argument("--severity", type=float, default=None,
                    help="severity in [0,1] for all effects (default: drawn from U(0.5, 1) with the seed)")
    ap.add_argument("--bench", action="store_true", help="time 1 and 16 images on CPU and MPS")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(0, 2 ** 31))
    rng = np.random.default_rng(seed)
    severity = args.severity if args.severity is not None else float(rng.uniform(0.5, 1.0))
    arr = load_image(args.image) if args.image else synthetic_fundus()
    source = Path(args.image).name if args.image else "synthetic"
    img = to_tensor(arr)
    print("seed %d, severity %.3f, image %s" % (seed, severity, source))

    params = od.sample_params(severity, rng)
    geom = od.field_geometry(img)
    single = [od.apply_illumination, od.apply_chromatic_aberration, od.apply_defocus, od.apply_glare]
    panels = [img] + [f(img, params) for f in single] + [od.apply_optics(img, params)]
    crop = pick_crop(params)
    OUT_DIR.mkdir(exist_ok=True)
    png = OUT_DIR / ("optics_demo_seed%d.png" % seed)
    save_figure([to_u8(p) for p in panels], panel_labels(params, seed, source, geom), crop, png)
    record = {"seed": seed, "severity": severity, "image": source, "field_geometry": asdict(geom),
              "zoom_crop_centre_xy": list(crop), "params": params.to_dict()}
    png.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("wrote %s\nwrote %s" % (png, png.with_suffix(".json")))

    failed = run_checks(img, seed)
    if args.bench:
        bench(img, seed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
