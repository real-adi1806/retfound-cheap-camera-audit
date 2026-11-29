"""Camera model and ablation (fix 3): a single-factor condition must run its own
step only, at exactly the value the combined tier of the same name uses."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import camera  # noqa: E402
import sources  # noqa: E402

STEPS = ("optics", "blur", "downsample", "sensor_noise", "jpeg")
STEP_FACTOR = {"optics": "optics", "blur": "blur", "downsample": "resolution",
               "sensor_noise": "noise", "jpeg": "jpeg"}


@pytest.fixture(scope="module")
def img():
    return sources.SyntheticSource(n=10).image("S0003", "L")


@pytest.fixture
def recorder(monkeypatch):
    """Replace every step with a pass-through that logs (step, params, rng state)."""
    calls = []

    def make(name):
        def fake(data, *args, **kw):
            rng = next((a for a in args if isinstance(a, np.random.Generator)), None)
            vals = {k: v for k, v in kw.items()}
            if name == "blur":
                vals = {"blur_sigma": args[0]}
            elif name == "downsample":
                vals = {"down": args[0]}
            elif name == "sensor_noise":
                vals = {"photons": args[1], "read_sd": args[2]}
            elif name == "jpeg":
                vals = {"jpeg_q": args[0]}
            calls.append((name, vals, None if rng is None else rng.bit_generator.state["state"]["state"]))
            return data
        return fake

    for s in STEPS:
        monkeypatch.setattr(camera, s, make(s))
    return calls


@pytest.mark.parametrize("cond", camera.ablation_conditions(camera.TIERS[1:]))
def test_each_ablation_condition_runs_only_its_own_step_with_tier_values(recorder, img, cond):
    factor, level = cond.split("@")
    camera.degrade(img, "S0003", "L", cond)
    assert [STEP_FACTOR[c[0]] for c in recorder] == [factor]
    expected = {k: camera.TIER_PARAMS[level][k] for k in camera.FACTORS[factor]}
    assert recorder[0][1] == expected


@pytest.mark.parametrize("tier", camera.TIERS[1:])
def test_combined_tier_runs_every_step_in_camera_order(recorder, img, tier):
    camera.degrade(img, "S0003", "L", tier)
    assert [c[0] for c in recorder] == list(STEPS)
    merged = {k: v for c in recorder for k, v in c[1].items()}
    assert merged == camera.TIER_PARAMS[tier]


def test_optics_and_noise_alone_draw_the_same_randomness_as_the_combined_tier(recorder, img):
    camera.degrade(img, "S0003", "L", "severe")
    combined = {c[0]: c[2] for c in recorder}
    recorder.clear()
    camera.degrade(img, "S0003", "L", "optics@severe")
    camera.degrade(img, "S0003", "L", "noise@severe")
    alone = {c[0]: c[2] for c in recorder}
    assert alone["optics"] == combined["optics"]
    assert alone["sensor_noise"] == combined["sensor_noise"]


def test_jpeg_alone_is_exactly_a_jpeg_round_trip(img):
    q = camera.TIER_PARAMS["severe"]["jpeg_q"]
    assert np.array_equal(camera.degrade(img, "S0003", "L", "jpeg@severe"), camera.jpeg(img, q))


def test_blur_alone_is_exactly_the_gaussian_psf(img):
    s = camera.TIER_PARAMS["severe"]["blur_sigma"]
    direct = camera.to_uint8(ndi.gaussian_filter(img.astype(np.float32) / 255.0, sigma=(s, s, 0)))
    assert np.array_equal(camera.degrade(img, "S0003", "L", "blur@severe"), direct)


def test_resolution_alone_is_box_down_then_bicubic_back(img):
    from PIL import Image
    d = camera.TIER_PARAMS["severe"]["down"]
    lo = camera.downsample(img, d)
    direct = np.asarray(Image.fromarray(lo).resize(img.shape[1::-1], Image.BICUBIC))
    out = camera.degrade(img, "S0003", "L", "resolution@severe")
    assert out.shape == img.shape and np.array_equal(out, direct)


@pytest.mark.parametrize("factor", list(camera.FACTORS))
def test_every_factor_alone_changes_the_image_and_keeps_its_size(img, factor):
    out = camera.degrade(img, "S0003", "L", "%s@moderate" % factor)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_single_factor_at_clean_is_refused():
    with pytest.raises(ValueError):
        camera.condition_params("blur@clean")


@pytest.mark.parametrize("seed", range(5))
def test_reflex_peaks_inside_the_model_crop_and_is_partly_transparent(seed):
    # Flat orange disc of radius 240 in a 512 frame. The model's centre crop keeps
    # 32..480 px; the arc's brightest point must land inside it and must not be
    # opaque white even at the extreme strength.
    s = 512
    yy, xx = np.mgrid[:s, :s]
    disc = (yy - 256) ** 2 + (xx - 256) ** 2 < 240 ** 2
    im = (disc[..., None] * np.array([150, 80, 40])).astype(np.uint8)
    geom = camera.fundus_geometry(im)
    out = camera.optics(im.astype(np.float32) / 255, geom, np.random.default_rng(seed),
                        haze=0.0, vignette=0.0, reflex=camera.TIER_PARAMS["extreme"]["reflex"], cast=0.0)
    lifted = out.mean(axis=2) - im.astype(np.float32).mean(axis=2) / 255
    py, px = np.unravel_index(np.argmax(lifted), lifted.shape)
    assert 32 <= py < 480 and 32 <= px < 480
    assert np.hypot(py - 256, px - 256) < 0.93 * 240
    assert out.max() < 0.95


def test_fundus_geometry_finds_the_disc(img):
    _, cy, cx, rad = camera.fundus_geometry(img)
    assert abs(cy - 256) < 3 and abs(cx - 256) < 3 and abs(rad - 235) < 4
