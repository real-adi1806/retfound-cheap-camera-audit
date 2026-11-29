"""
Test 1: does FINE-TUNING RETFound change the audit's answer?

Same cohort, same patient-level outer folds as the audit (same seed, same
duplicate-pair groups), same metrics. Inside each outer training fold:
  1. Hold out 20% of patients (group-stratified) as an inner validation set.
  2. Fine-tune RETFound on CLEAN photos of the rest: the last 4 of 24
     transformer blocks + fc_norm + a new one-logit head; everything before stays
     frozen. Every image carries its patient's label. AdamW with the official
     RETFound recipe (blr 5e-3 scaled by batch/256, layer decay 0.65, weight
     decay 0.05, drop path 0.2, min lr 1e-6, head init std 2e-5). Early stopping
     on patient-level validation log loss.
  3. Stack: unpenalised logistic regression of the label on age + sex + image
     logit, fitted on the VALIDATION patients (their logits come from a network
     that never trained on them). Model A (age + sex) is fitted on the whole
     outer training fold, exactly as in the audit.
  4. Score held-out patients at every tier; a patient's image logit is the mean
     of the two eyes' logits.

Checkpoints after every epoch (trainable weights, AdamW state, history), and
saves test logits per condition, so a killed run resumes where it stopped.

USAGE
    .venv/bin/python finetune_retfound.py --smoke     # fold 1, ~300 training images, 2 epochs, timing only
    .venv/bin/python finetune_retfound.py             # the full run (all 5 folds), resumable
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from calib import auc
from camera import SEED, TIERS, degrade
from crossfit import N_FOLDS, group_ids
from encoders import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, RESIZE_TO

HERE = Path(__file__).resolve().parent

CONFIG = dict(
    unfrozen_blocks=4,       # of 24; the reasons are in RESULTS.md, "Test 1: fine-tuning"
    blr=5e-3, layer_decay=0.65, weight_decay=0.05, drop_path=0.2, min_lr=1e-6, head_init_std=2e-5,
    batch=32, max_epochs=15, warmup_epochs=1, patience=3,
    max_rotation_deg=10.0, resize=RESIZE_TO, crop=INPUT_SIZE, seed=SEED)
N_BOOT = 1000
WORKERS = 8


# ---------------------------------------------------------------------------
# Splits. The outer split is the audit's split, call for call.
# ---------------------------------------------------------------------------
def outer_folds(patients, dup_groups, seed=SEED):
    """Exactly the call crossfit.oof_predictions makes, so fold k here is fold k there."""
    y = patients.label.to_numpy()
    clin = patients[["age", "sex"]].to_numpy(float)
    g = group_ids(patients, dup_groups)
    return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed).split(clin, y, g))


def inner_split(tr, patients, dup_groups, seed=SEED, n_splits=5):
    """Split an outer training fold into fit and validation rows (1 of n_splits
    group-stratified folds), so a duplicate pair never straddles fit and validation."""
    y = patients.label.to_numpy()[tr]
    g = group_ids(patients, dup_groups)[tr]
    fit, val = next(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + 1).split(tr, y, g))
    return tr[fit], tr[val]


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------
def _normalise(a):
    import torch
    a = (a - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def eval_transform(img, resize=RESIZE_TO, crop=INPUT_SIZE):
    """The official eval transform, identical to encoders.preprocess at 256/224 (tested)."""
    im = Image.fromarray(img).resize((resize, resize), Image.BICUBIC)
    o = (resize - crop) // 2
    return _normalise(np.asarray(im.crop((o, o, o + crop, o + crop))).astype(np.float32) / 255.0)


def train_transform(img, rng, resize=RESIZE_TO, crop=INPUT_SIZE, max_rot=10.0):
    """Light augmentation: small rotation, random crop, horizontal flip. No colour,
    blur or noise augmentation, so the network is trained on clean photos only."""
    im = Image.fromarray(img).resize((resize, resize), Image.BICUBIC)
    im = im.rotate(float(rng.uniform(-max_rot, max_rot)), resample=Image.BILINEAR)
    ox, oy = (int(v) for v in rng.integers(0, resize - crop + 1, 2))
    a = np.asarray(im.crop((ox, oy, ox + crop, oy + crop))).astype(np.float32) / 255.0
    if rng.random() < 0.5:
        a = a[:, ::-1]
    return _normalise(a)


def image_items(patients, rows):
    """(patient_id, eye, label) for both eyes of each row."""
    p = patients.iloc[rows]
    return [(pid, eye, float(y)) for pid, y in zip(p.patient_id, p.label) for eye in ("L", "R")]


def prefetched(items, make, batch):
    """Yield (items, tensors) batches; the next batch is prepared on CPU threads
    while the caller runs the current one on the GPU (the audit's pattern)."""
    import torch
    chunks = [items[i:i + batch] for i in range(0, len(items), batch)]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        nxt = [ex.submit(make, i, it) for i, it in enumerate(chunks[0])] if chunks else []
        for bi, chunk in enumerate(chunks):
            cur = nxt
            if bi + 1 < len(chunks):
                off = (bi + 1) * batch
                nxt = [ex.submit(make, off + i, it) for i, it in enumerate(chunks[bi + 1])]
            yield chunk, torch.stack([f.result() for f in cur])


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def build_net(vit, cfg):
    """Wrap a timm-style ViT (patch_embed, cls_token, pos_embed, pos_drop, blocks,
    fc_norm) for partial fine-tuning. Features are the audit's: fc_norm of the
    mean of the patch tokens (CLS excluded)."""
    import torch
    from timm.layers import DropPath, trunc_normal_
    from torch import nn

    class FineTuneNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit = vit
            depth = len(vit.blocks)
            self.k = depth - cfg["unfrozen_blocks"]
            self.head = nn.Linear(vit.fc_norm.normalized_shape[0], 1)
            trunc_normal_(self.head.weight, std=cfg["head_init_std"])
            nn.init.zeros_(self.head.bias)
            for p in self.parameters():
                p.requires_grad = False
            for m in list(vit.blocks[self.k:]) + [vit.fc_norm, self.head]:
                for p in m.parameters():
                    p.requires_grad = True
            for i in range(self.k, depth):        # official linear drop-path schedule, unfrozen blocks only
                rate = cfg["drop_path"] * i / max(depth - 1, 1)
                vit.blocks[i].drop_path1, vit.blocks[i].drop_path2 = DropPath(rate), DropPath(rate)

        def train(self, mode=True):
            super().train(mode)
            for blk in self.vit.blocks[:self.k]:  # frozen part always runs in eval mode
                blk.eval()
            return self

        def features(self, x):
            v = self.vit
            with torch.no_grad():
                h = v.patch_embed(x)
                h = torch.cat((v.cls_token.expand(h.shape[0], -1, -1), h), dim=1) + v.pos_embed
                h = v.pos_drop(h)
                for blk in v.blocks[:self.k]:
                    h = blk(h)
            for blk in v.blocks[self.k:]:
                h = blk(h)
            return v.fc_norm(h[:, 1:, :].mean(dim=1))

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)

        def layer_id(self, name):
            if name.startswith("vit.blocks."):
                return int(name.split(".")[2]) + 1
            return len(self.vit.blocks) + 1       # fc_norm and head, as param_groups_lrd does

    return FineTuneNet()


def param_groups(net, cfg):
    """Official layer-wise lr decay; no weight decay on 1-D params (norms, biases)."""
    n_layers = len(net.vit.blocks) + 1
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        lid = net.layer_id(name)
        wd = 0.0 if p.ndim == 1 else cfg["weight_decay"]
        key = (lid, wd)
        groups.setdefault(key, {"params": [], "weight_decay": wd, "lr_scale": cfg["layer_decay"] ** (n_layers - lid)})
        groups[key]["params"].append(p)
    return list(groups.values())


def lr_at(epoch_float, cfg):
    """Official schedule: linear warmup, then half-cycle cosine to min_lr."""
    lr = cfg["blr"] * cfg["batch"] / 256
    if epoch_float < cfg["warmup_epochs"]:
        return lr * epoch_float / cfg["warmup_epochs"]
    t = (epoch_float - cfg["warmup_epochs"]) / max(cfg["max_epochs"] - cfg["warmup_epochs"], 1)
    return cfg["min_lr"] + (lr - cfg["min_lr"]) * 0.5 * (1 + np.cos(np.pi * t))


def trainable_state(net):
    return {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}


def save_atomic(obj, path):
    import torch
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Train and score
# ---------------------------------------------------------------------------
def patient_logits(net, src, items, cond, device, cfg, label=None):
    """Mean of the two eyes' logits per patient, in the order of `items` (L then R)."""
    import torch
    net.eval()
    out, t0 = [], time.time()
    make = lambda i, it: eval_transform(degrade(src.image(it[0], it[1]), it[0], it[1], cond),  # noqa: E731
                                        cfg["resize"], cfg["crop"])
    with torch.no_grad():
        for _, x in prefetched(items, make, cfg["batch"]):
            out.append(net(x.to(device)).float().cpu().numpy())
    z = np.concatenate(out) if out else np.zeros(0)
    if label:
        print("  [%s] %d images in %.0fs (%.1f img/s)" % (label, len(items), time.time() - t0,
                                                         len(items) / max(time.time() - t0, 1e-9)), flush=True)
    return z.reshape(-1, 2).mean(axis=1), float(len(items) / max(time.time() - t0, 1e-9))


def _log_loss(y, z):
    p = np.clip(1 / (1 + np.exp(-z)), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_trainable(net, sd):
    """Load saved trainable weights; refuse silently missing or foreign keys."""
    res = net.load_state_dict(sd, strict=False)
    want = {n for n, p in net.named_parameters() if p.requires_grad}
    if res.unexpected_keys or want - set(sd):
        raise RuntimeError("checkpoint does not match the network: unexpected %s, missing %s"
                           % (res.unexpected_keys[:3], sorted(want - set(sd))[:3]))


def train_one_epoch(net, opt, src, fit_items, cfg, device, fold, ep):
    """One epoch with a seed fixed by (seed, fold, epoch), so a resumed epoch is the
    same epoch. Returns mean loss, last lr, seconds, images per second after the
    first step (which carries MPS warm-up)."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(cfg["seed"] * 1000 + fold * 100 + ep)        # dropout and drop path
    order = np.random.default_rng([cfg["seed"], fold, ep]).permutation(len(fit_items))
    items = [fit_items[i] for i in order]
    make = lambda i, it: train_transform(src.image(it[0], it[1]),  # noqa: E731
                                         np.random.default_rng([cfg["seed"], fold, ep, i]),
                                         cfg["resize"], cfg["crop"], cfg["max_rotation_deg"])
    steps = int(np.ceil(len(fit_items) / cfg["batch"]))
    net.train()
    t0, losses, n_seen, t_first, lr = time.time(), [], 0, None, 0.0
    for s, (chunk, x) in enumerate(prefetched(items, make, cfg["batch"])):
        lr = lr_at(ep + s / steps, cfg)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_scale"]
        y = torch.tensor([it[2] for it in chunk], dtype=torch.float32, device=device)
        loss = F.binary_cross_entropy_with_logits(net(x.to(device)), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if s == 0:
            t_first = time.time()
        else:
            n_seen += len(chunk)
    t_end = time.time()
    rate = n_seen / (t_end - t_first) if n_seen else float("nan")
    return float(np.mean(losses)), float(lr), t_end - t0, rate


def train_fold(net, src, fit_items, val_items, fold_dir, cfg, device, fold, stop_after_epoch=None):
    """`fold` is 0-based (it seeds the run); logs print it 1-based. Fine-tune with early stopping on validation log loss; resumable from
    fold_dir/state.pt. Leaves the best weights in fold_dir/best.pt and loaded in
    `net`. Returns the per-epoch history."""
    import torch
    fold_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(param_groups(net, cfg), lr=0.0, betas=(0.9, 0.999))
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    state_path, best_path = fold_dir / "state.pt", fold_dir / "best.pt"
    st = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "bad": 0, "history": [], "done": False}
    if state_path.exists():
        ck = torch.load(state_path, map_location="cpu", weights_only=True)
        if ck["cfg_sha"] != cfg_sha:
            raise RuntimeError("%s was made with a different config; move it away to start fresh" % state_path)
        st = ck["st"]
        if not st["done"]:
            load_trainable(net, ck["weights"])
            opt.load_state_dict(ck["opt"])
        print("  fold %d: resuming after epoch %d%s" % (fold + 1, st["epoch"], ", training already finished"
                                                         if st["done"] else ""), flush=True)
    val_y = np.array([it[2] for it in val_items[::2]])
    while not st["done"]:
        ep = st["epoch"]
        loss, lr, t_train, rate = train_one_epoch(net, opt, src, fit_items, cfg, device, fold, ep)
        zv, val_rate = patient_logits(net, src, val_items, "clean", device, cfg)
        vl = _log_loss(val_y, zv)
        st["history"].append({"epoch": ep + 1, "train_loss": loss, "val_log_loss": vl,
                              "val_auc": float(auc(val_y, zv)), "train_s": t_train,
                              "train_img_s_after_first_batch": rate, "val_img_s": val_rate, "lr_end": lr})
        if vl < st["best_loss"] - 1e-4:
            st.update(best_loss=vl, best_epoch=ep + 1, bad=0)
            save_atomic(trainable_state(net), best_path)
        else:
            st["bad"] += 1
        st["epoch"] = ep + 1
        st["done"] = st["bad"] >= cfg["patience"] or st["epoch"] >= cfg["max_epochs"]
        save_atomic({"cfg_sha": cfg_sha, "weights": trainable_state(net), "opt": opt.state_dict(), "st": st},
                    state_path)
        print("  fold %d epoch %d: train loss %.4f, val log loss %.4f, val AUC %.3f, %.0fs (%.1f img/s)%s"
              % (fold + 1, ep + 1, loss, vl, st["history"][-1]["val_auc"], t_train, rate,
                 ", best so far" if st["best_epoch"] == ep + 1 else ""), flush=True)
        if stop_after_epoch is not None and st["epoch"] >= stop_after_epoch and not st["done"]:
            return st["history"]                       # a simulated kill, for the resume test
    # Training is over: keep the history, drop the weights and optimizer state (about 0.6 GB).
    save_atomic({"cfg_sha": cfg_sha, "weights": None, "opt": None, "st": st}, state_path)
    load_trainable(net, torch.load(best_path, map_location="cpu", weights_only=True))
    return st["history"]


def score_fold(net, src, patients, te, val, fold_dir, conditions, cfg, device, fold):
    """Patient logits for validation (clean) and test rows (every condition), one
    file each, so an interrupted scoring pass resumes per condition."""
    out = {}
    for name, rows, conds in (("val", val, ["clean"]), ("test", te, conditions)):
        items = image_items(patients, rows)
        for c in conds:
            f = fold_dir / ("%s_%s.npy" % (name, c))
            if not f.exists():
                z, _ = patient_logits(net, src, items, c, device, cfg, label="fold %d %s %s" % (fold, name, c))
                np.save(f, z)
            out[(name, c)] = np.load(f)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def cached_logits(fd, conditions):
    """A finished fold's saved logits, or None if the fold or any condition is missing."""
    files = {("val", "clean"): fd / "val_clean.npy", **{("test", c): fd / ("test_%s.npy" % c) for c in conditions}}
    if not (fd / "done.json").exists() or not all(f.exists() for f in files.values()):
        return None
    return {k: np.load(f) for k, f in files.items()}


def run_fold(k, folds, src, cfg, conditions, out, smoke):
    """Train (or resume) and score one outer fold. Returns its logits and timing."""
    import torch
    from encoders import RetFoundEncoder
    pats = src.patients
    tr, te, val = folds[k]
    fit = np.setdiff1d(tr, val)
    if smoke:                                    # a few hundred images from the same fold split
        rng = np.random.default_rng(SEED)
        fit, val, te = (np.sort(rng.choice(r, m, replace=False)) for r, m in ((fit, 150), (val, 40), (te, 40)))
        folds[k] = (tr, te, val)
    fd = out / ("fold%d" % (k + 1))
    enc = RetFoundEncoder()                      # fresh pretrained weights for every fold, never the last fold's
    device = enc.device
    net = build_net(enc.model, cfg).to(device)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("fold %d: %d fit, %d val, %d test patients; %.1fM of %.1fM parameters trainable"
          % (k + 1, len(fit), len(val), len(te), n_train / 1e6, sum(p.numel() for p in net.parameters()) / 1e6),
          flush=True)
    hist = train_fold(net, src, image_items(pats, fit), image_items(pats, val), fd, cfg, device, k)
    t0 = time.time()
    lg = score_fold(net, src, pats, te, val, fd, conditions, cfg, device, k + 1)
    timing = {"history": hist, "score_s": time.time() - t0,
              "n_score_images": 2 * len(te) * len(conditions) + 2 * len(val)}
    (fd / "done.json").write_text(json.dumps({"history": hist, "config": cfg, "conditions": conditions}, indent=1))
    del net, enc
    if device == "mps":
        torch.mps.empty_cache()
    return lg, timing


def smoke_projection(timing, full_sizes, n_patients):
    """Seconds per full-size epoch and the projected full run, from the smoke timings."""
    h = timing["history"]
    train_rate = h[-1]["train_img_s_after_first_batch"]   # last epoch: kernels already warm
    val_rate = float(np.median([r["val_img_s"] for r in h]))
    score_rate = timing["n_score_images"] / timing["score_s"]
    n_fit, n_val = (float(np.mean(v)) for v in zip(*full_sizes))
    epoch_s = 2 * n_fit / train_rate + 2 * n_val / val_rate
    score_s = 2 * n_patients * len(TIERS) / score_rate + N_FOLDS * 2 * n_val / val_rate
    return {"train_img_s": train_rate, "val_img_s": val_rate, "score_img_s_incl_degradation": score_rate,
            "full_fold_fit_patients": n_fit, "full_fold_val_patients": n_val,
            "full_epoch_s": epoch_s, "full_scoring_s_5_tiers": score_s,
            "projected_hours_by_epochs_per_fold": {str(e): (N_FOLDS * e * epoch_s + score_s) / 3600
                                                   for e in (5, 8, CONFIG["max_epochs"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="fold 1, a few hundred images, 2 epochs, timing only")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--conditions", default=",".join(TIERS))
    ap.add_argument("--max-epochs", type=int, default=CONFIG["max_epochs"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    from finetune_report import metrics_frame, stack_and_score, write_results
    from sources import RealSource

    cfg = dict(CONFIG, max_epochs=2 if a.smoke else a.max_epochs)
    conditions = ["clean", "severe"] if a.smoke else [c.strip() for c in a.conditions.split(",")]
    if "clean" not in conditions or set(conditions) - set(TIERS):
        raise SystemExit("--conditions must include clean and use tier names from %s" % TIERS)
    run_folds = [0] if a.smoke else [int(k) - 1 for k in a.folds.split(",")]
    out = HERE / ("smoke_out/finetune" if a.smoke else "finetune_out")
    if a.smoke and out.exists():
        import shutil
        shutil.rmtree(out)                       # a smoke run times a fresh start, never a resume
    res_dir = out if a.smoke else HERE / "results" / "finetune"
    res_dir.mkdir(parents=True, exist_ok=True)
    src = RealSource()
    pats = src.patients
    folds = [(tr, te, inner_split(tr, pats, src.dup_groups)[1]) for tr, te in outer_folds(pats, src.dup_groups)]
    full_sizes = [(len(tr) - len(val), len(val)) for tr, te, val in folds]
    logits, timing = {}, {}
    for k in range(N_FOLDS):
        done = None if a.smoke else cached_logits(out / ("fold%d" % (k + 1)), conditions)
        if done is not None:
            logits[k] = done
            print("fold %d already complete, logits loaded" % (k + 1))
        elif k in run_folds:
            logits[k], timing[k] = run_fold(k, folds, src, cfg, conditions, out, a.smoke)

    if a.smoke:
        proj = smoke_projection(timing[0], full_sizes, len(pats))
        (out / "smoke_timing.json").write_text(json.dumps({"history": timing[0]["history"], "projection": proj},
                                                          indent=1))
        res = stack_and_score(pats, src.dup_groups, folds, logits, conditions)
        print("\nSMOKE ONLY (40 test patients, 2 epochs): the metrics mean nothing; the pipeline ran end to end.")
        print(metrics_frame(res, conditions, 50)[["condition", "model", "n", "auc", "intercept", "oe", "ece"]]
              .to_string(index=False))
        print("\nprojection: %s" % json.dumps(proj, indent=1))
        return 0
    if len(logits) < N_FOLDS:
        print("folds complete: %s; run the rest to get pooled metrics" % sorted(k + 1 for k in logits))
        return 0
    write_results(src, folds, logits, conditions, res_dir, cfg, a.n_boot, HERE / "results" / "metrics_by_tier.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
