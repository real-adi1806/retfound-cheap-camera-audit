"""Fine-tuning (test 1): fold integrity against the audit, the feature path, and
resume after a kill. A tiny timm ViT on CPU stands in for RETFound."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import camera  # noqa: E402
import crossfit  # noqa: E402
import encoders  # noqa: E402
import finetune_retfound as ft  # noqa: E402
import sources  # noqa: E402

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")
HERE = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fold integrity
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synth():
    src = sources.SyntheticSource(n=200)
    E = np.random.default_rng(0).normal(size=(200, 8))
    return src, E


def test_outer_folds_are_the_audit_folds(synth):
    src, E = synth
    res = crossfit.oof_predictions(src.patients, {"clean": E}, src.dup_groups, camera.SEED, log=lambda s: None)
    folds = ft.outer_folds(src.patients, src.dup_groups, camera.SEED)
    assert len(folds) == crossfit.N_FOLDS
    for k, (tr, te) in enumerate(folds):
        assert (res["fold_of"][te] == k).all()
        assert (res["fold_of"][tr] != k).all()


def test_every_patient_tested_once_and_validation_stays_inside_training(synth):
    src, _ = synth
    g = crossfit.group_ids(src.patients, src.dup_groups)
    seen = np.zeros(len(g), int)
    for tr, te in ft.outer_folds(src.patients, src.dup_groups):
        fit, val = ft.inner_split(tr, src.patients, src.dup_groups)
        seen[te] += 1
        assert set(val) < set(tr) and not set(val) & set(te) and not set(fit) & set(val)
        assert set(fit) | set(val) == set(tr)
        for part in (fit, val, te):                       # a duplicate pair never straddles two parts
            for grp in src.dup_groups:
                idx = np.flatnonzero(src.patients.patient_id.isin(grp))
                assert np.isin(idx, part).all() or not np.isin(idx, part).any()
        assert 0.15 < len(val) / len(tr) < 0.25
    assert (seen == 1).all()


@pytest.mark.skipif(not sources.INFO.exists(), reason="real China-Fundus-CIMT data not on this machine")
def test_real_cohort_folds_match_the_finished_audit():
    src = sources.RealSource()
    folds = ft.outer_folds(src.patients, src.dup_groups)
    log = pd.read_csv(HERE / "results" / "fold_log.csv")
    assert [len(te) for _, te in folds] == list(log.n_test)
    oof = HERE / "results" / "oof_predictions_by_tier.csv"          # written by recalibration.py
    if oof.exists():
        fold_col = pd.read_csv(oof, dtype={"patient_id": str}).fold.to_numpy()
        for k, (_, te) in enumerate(folds):
            assert (fold_col[te] == k + 1).all()


# ---------------------------------------------------------------------------
# Transforms and network
# ---------------------------------------------------------------------------
def test_eval_transform_is_the_audit_preprocess():
    img = sources.SyntheticSource(n=10).image("S0003", "L")
    assert torch.equal(ft.eval_transform(img), encoders.preprocess(img))


def test_train_transform_is_deterministic_per_seed():
    img = sources.SyntheticSource(n=10).image("S0003", "L")
    a = ft.train_transform(img, np.random.default_rng([1, 2, 3]))
    b = ft.train_transform(img, np.random.default_rng([1, 2, 3]))
    assert a.shape == (3, encoders.INPUT_SIZE, encoders.INPUT_SIZE) and torch.equal(a, b)


def tiny_vit(seed=0):
    from timm.models.vision_transformer import VisionTransformer
    torch.manual_seed(seed)
    return VisionTransformer(img_size=32, patch_size=8, embed_dim=32, depth=4, num_heads=2, num_classes=0,
                             global_pool="avg", class_token=True)


TINY = dict(ft.CONFIG, unfrozen_blocks=2, batch=8, max_epochs=3, warmup_epochs=1, patience=10,
            resize=40, crop=32)


def tiny_net(seed=0):
    vit = tiny_vit(seed)
    torch.manual_seed(seed + 1)
    return ft.build_net(vit, TINY)


def test_features_equal_the_audit_feature_path():
    # The audit's embedding equals timm's own average-pool path (README); the
    # fine-tune network must start from exactly that vector.
    vit = tiny_vit()
    ref = copy.deepcopy(vit).eval()
    net = ft.build_net(vit, TINY).eval()
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        want = ref.forward_head(ref.forward_features(x), pre_logits=True)
        assert torch.allclose(net.features(x), want, atol=1e-6)


def test_only_the_last_blocks_fc_norm_and_head_train_with_official_layer_decay():
    net = tiny_net()

    def owner(name):
        parts = name.split(".")
        return ".".join(parts[:3]) if name.startswith("vit.blocks.") else ".".join(parts[:-1])
    trainable = {owner(n) for n, p in net.named_parameters() if p.requires_grad}
    assert trainable == {"vit.blocks.2", "vit.blocks.3", "vit.fc_norm", "head"}
    assert not any(p.requires_grad for n, p in net.named_parameters() if n.startswith(("vit.patch", "vit.blocks.0")))
    scales = {round(g["lr_scale"], 6) for g in ft.param_groups(net, TINY)}
    assert scales == {1.0, 0.65, round(0.65 ** 2, 6)}                        # head and fc_norm 1, then 0.65 per block


# ---------------------------------------------------------------------------
# Resume after a kill
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_data():
    src = sources.SyntheticSource(n=24)
    items = ft.image_items(src.patients, np.arange(24))
    fit, val = items[:32], items[32:]
    assert len({it[2] for it in val}) == 2                       # both classes, so the val AUC is defined
    return src, fit, val


def comparable(hist):
    return [{k: r[k] for k in ("epoch", "train_loss", "val_log_loss", "val_auc", "lr_end")} for r in hist]


def test_a_killed_run_resumes_to_the_same_weights_as_an_unbroken_run(tiny_data, tmp_path):
    src, fit, val = tiny_data
    full = ft.train_fold(tiny_net(), src, fit, val, tmp_path / "full", TINY, "cpu", fold=0)
    first = ft.train_fold(tiny_net(), src, fit, val, tmp_path / "killed", TINY, "cpu", fold=0, stop_after_epoch=1)
    assert len(first) == 1
    resumed = ft.train_fold(tiny_net(), src, fit, val, tmp_path / "killed", TINY, "cpu", fold=0)
    assert comparable(resumed) == comparable(full) and len(full) == 3
    a = torch.load(tmp_path / "full" / "best.pt", weights_only=True)
    b = torch.load(tmp_path / "killed" / "best.pt", weights_only=True)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_finished_fold_is_not_retrained_and_its_state_is_slimmed(tiny_data, tmp_path):
    src, fit, val = tiny_data
    ft.train_fold(tiny_net(), src, fit, val, tmp_path, TINY, "cpu", fold=0)
    ck = torch.load(tmp_path / "state.pt", weights_only=True)
    assert ck["st"]["done"] and ck["weights"] is None and ck["opt"] is None
    mtime = (tmp_path / "best.pt").stat().st_mtime_ns
    net = tiny_net(seed=5)                                       # different init: weights must come from best.pt
    hist = ft.train_fold(net, src, fit, val, tmp_path, TINY, "cpu", fold=0)
    assert len(hist) == 3 and (tmp_path / "best.pt").stat().st_mtime_ns == mtime
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert all(torch.equal(p.detach(), best[n]) for n, p in net.named_parameters() if p.requires_grad)


def test_resume_refuses_a_checkpoint_made_with_another_config(tiny_data, tmp_path):
    src, fit, val = tiny_data
    ft.train_fold(tiny_net(), src, fit, val, tmp_path, TINY, "cpu", fold=0, stop_after_epoch=1)
    with pytest.raises(RuntimeError, match="different config"):
        ft.train_fold(tiny_net(), src, fit, val, tmp_path, dict(TINY, blr=1e-3), "cpu", fold=0)
