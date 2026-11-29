"""
Encoders. RetFoundEncoder is the frozen RETFound_mae_natureCFP model on the
official feature path; StubEncoder is a random projection that lets --smoke run
with no download. Both split prepare() (CPU, thread-safe) from embed() (one
batched forward pass), so preprocessing can overlap the model.
"""

from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = 224            # RETFound's own eval size
RESIZE_TO = 256             # official eval transform: resize 256 (bicubic), centre crop 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RETFOUND_REPO = "YukunZhou/RETFound_mae_natureCFP"
RETFOUND_FILE = "RETFound_mae_natureCFP.pth"


def preprocess(img):
    """RETFound's own eval transform: bicubic resize to 256, centre crop 224,
    ImageNet mean/std. Applied to every condition identically. The crop drops
    the outer 6% per side, so artefacts at the very rim of the field are partly
    cut; the reflex arc sits at 0.80 to 0.90 of the radius to stay inside it."""
    import torch
    im = Image.fromarray(img).resize((RESIZE_TO, RESIZE_TO), Image.BICUBIC)
    o = (RESIZE_TO - INPUT_SIZE) // 2
    im = im.crop((o, o, o + INPUT_SIZE, o + INPUT_SIZE))
    a = np.asarray(im).astype(np.float32) / 255.0
    a = (a - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class StubEncoder:
    """NOT RETFOUND. Deterministic random projection of a 32x32 colour thumbnail.
    It exists so --smoke can run end to end with no download and so degradation
    visibly moves the embeddings. Its numbers mean nothing about RETFound."""
    tag = "STUB_random_projection_NOT_RETFOUND"
    dim = 128

    def __init__(self):
        self.W = np.random.default_rng(1234).normal(0, 1, (32 * 32 * 3, self.dim)).astype(np.float32)
        self.info = {"encoder": self.tag, "revision": "none"}

    def prepare(self, im):
        return np.asarray(Image.fromarray(im).resize((32, 32), Image.BOX)).astype(np.float32) / 255.0

    def embed(self, prepared):
        return np.stack([(t.reshape(-1) - 0.4) @ self.W / 30.0 for t in prepared])


class RetFoundEncoder:
    """Frozen RETFound_mae_natureCFP, built exactly as the official repo builds it
    for fine-tuning (models_vit.py, global_pool=True, the main_finetune.py default):
    ViT-L/16 at 224 px, mean over the 196 patch tokens (CLS excluded), then
    fc_norm. Embedding dim 1024.

    The checkpoint is an MAE PRETRAINING file (encoder, decoder, optimizer state).
    It has `norm.*` but no `fc_norm.*`. The official code deletes `norm` when
    global_pool is on and lets `fc_norm` keep its fresh LayerNorm init (weight 1,
    bias 0); we do the same, so the pooled vector is layer-normalised without a
    learned affine. The downstream StandardScaler would absorb a per-feature
    affine anyway, so only the per-sample normalisation matters."""
    tag = "RETFound_mae_natureCFP"
    dim = 1024
    feature_path = ("official models_vit.py global_pool=True: mean of 196 patch tokens after block 24 "
                    "(CLS excluded), then fc_norm = LayerNorm(eps 1e-6) at its fresh init (weight 1, bias 0) "
                    "because the MAE checkpoint has no fc_norm; checkpoint norm.* dropped as the official code does")

    def __init__(self, trust_pickle=False):
        import argparse as _argparse
        import torch
        import timm
        import timm.models.vision_transformer as tvit
        from functools import partial
        from torch import nn
        from huggingface_hub import hf_hub_download

        class VisionTransformer(tvit.VisionTransformer):
            def __init__(self, global_pool=True, **kw):
                super().__init__(**kw)
                self.global_pool = global_pool
                norm_layer, ed = kw["norm_layer"], kw["embed_dim"]
                self.fc_norm = norm_layer(ed)
                del self.norm

            def forward_features(self, x):
                B = x.shape[0]
                x = self.patch_embed(x)
                x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1) + self.pos_embed
                x = self.pos_drop(x)
                for blk in self.blocks:
                    x = blk(x)
                return self.fc_norm(x[:, 1:, :].mean(dim=1, keepdim=True))

        self.torch = torch
        try:        # the lead downloads the file once; never start a second download by accident
            path = hf_hub_download(repo_id=RETFOUND_REPO, filename=RETFOUND_FILE, local_files_only=True)
        except Exception:
            path = hf_hub_download(repo_id=RETFOUND_REPO, filename=RETFOUND_FILE)
        # The pickle's only non-tensor object is the training argparse.Namespace
        # (checked 31 Oct with get_unsafe_globals_in_checkpoint), so allowlisting that
        # one class keeps weights_only=True and no code can run on load.
        try:
            with torch.serialization.safe_globals([_argparse.Namespace]):
                ck = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            if not trust_pickle:
                raise RuntimeError(
                    "Checkpoint needs full pickle loading, which can execute code. "
                    "Re-run with --trust-checkpoint-pickle only if you accept that for "
                    "the official gated file. (%s)" % str(e)[:120])
            ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        sd = {k.replace("backbone.", ""): v for k, v in sd.items()}
        model = VisionTransformer(
            global_pool=True, img_size=INPUT_SIZE, num_classes=0, patch_size=16, embed_dim=1024,
            depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6))
        res = model.load_state_dict(sd, strict=False)
        # Same check as the official main_finetune.py: with global pooling the ONLY
        # weights the checkpoint may lack are fc_norm's (num_classes=0 means no head).
        if set(res.missing_keys) - {"fc_norm.weight", "fc_norm.bias"}:
            raise RuntimeError("Encoder weights missing from checkpoint: %s" % sorted(res.missing_keys)[:5])
        self.fc_norm_loaded = not res.missing_keys
        unexpected = sorted({k.split(".")[0] for k in res.unexpected_keys})
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = model.eval().to(self.device)
        self.info = {
            "encoder": self.tag, "repo": RETFOUND_REPO,
            # The snapshot dir (NOT the resolved symlink, which lands in blobs/) is the commit sha.
            "revision": Path(path).parent.name,
            "checkpoint_sha256": Path(path).resolve().name,  # HF stores LFS blobs under their SHA-256
            "checkpoint_epoch": ck.get("epoch"), "feature_path": self.feature_path,
            "fc_norm_from_checkpoint": self.fc_norm_loaded,
            "checkpoint_keys": len(sd), "unexpected_key_groups_ignored": unexpected,
            "device": self.device, "dtype": "float32", "timm": timm.__version__, "torch": torch.__version__}

    def prepare(self, im):
        return preprocess(im)

    def embed(self, prepared):
        torch = self.torch
        x = torch.stack(prepared).to(self.device)
        with torch.no_grad():
            f = self.model.forward_features(x)
        return f.reshape(f.shape[0], -1).float().cpu().numpy()
