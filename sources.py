"""
Data sources: the real China-Fundus-CIMT photographs, and a synthetic set for
--smoke whose image brightness carries a latent that also drives the label.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# The China-Fundus-CIMT download (CC0): a folder holding data_info.json and "Fundus_CIMT_2903 Dataset/".
CIMT_DATA = Path(os.environ.get("CIMT_DATA_DIR", Path(__file__).resolve().parent / "data"))
IMG_DIR = CIMT_DATA / "Fundus_CIMT_2903 Dataset"
INFO = CIMT_DATA / "data_info.json"

# Two different patient ids that point at byte-identical image files
# (dupcheck.log; re-hashed 31 Oct: exactly these 4 shared files, both eyes).
# They must never straddle a train/test boundary.
DUP_GROUPS = [["533606001", "533682001"], ["545595003", "669579001"]]


class RealSource:
    name = "China-Fundus-CIMT"

    def __init__(self):
        raw = json.loads(INFO.read_text())
        df = pd.DataFrame.from_dict(raw, orient="index")
        df.index.name = "patient_id"
        df = df.reset_index()
        assert ((df.thickness >= 0.9).astype(int) == df.label).all()
        self.patients = pd.DataFrame({
            "patient_id": df.patient_id.astype(str), "age": df.True_age.astype(float),
            "sex": df.gender.astype(float), "label": df.label.astype(int),
            "left": df.left_eye, "right": df.right_eye})
        self.dup_groups = DUP_GROUPS
        # One lookup table, not a set_index per call: image() runs ~6,000 times per condition.
        self._files = {r.patient_id: {"L": r.left, "R": r.right} for r in self.patients.itertuples()}

    def image(self, pid, eye):
        return np.asarray(Image.open(IMG_DIR / self._files[pid][eye]).convert("RGB"))


class SyntheticSource:
    """Fundus-like discs whose brightness carries a latent that also drives the
    label, so the stub encoder has real signal to lose when the image degrades."""
    name = "SYNTHETIC"

    def __init__(self, n=200, seed=7):
        rng = np.random.default_rng(seed)
        ids = ["S%04d" % i for i in range(n)]
        age = rng.uniform(20, 80, n)
        sex = rng.integers(0, 2, n).astype(float)
        z = rng.normal(0, 1, n)
        logit = -0.5 + 0.06 * (age - 50) + 0.4 * sex + 1.1 * z
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        self.z = dict(zip(ids, z))
        self.alias = {ids[2]: ids[1]}           # two patients, one photograph: tests grouping
        self.patients = pd.DataFrame({"patient_id": ids, "age": age, "sex": sex, "label": y})
        self.patients.loc[2, ["age", "sex", "label"]] = self.patients.loc[1, ["age", "sex", "label"]].values
        self.z[ids[2]] = self.z[ids[1]]
        self.dup_groups = [[ids[1], ids[2]]]

    def image(self, pid, eye):
        pid = self.alias.get(pid, pid)
        rng = np.random.default_rng(int(pid[1:]) * 2 + (eye == "R"))
        s = 512
        yy, xx = np.mgrid[:s, :s].astype(np.float32)
        r = np.sqrt((yy - s / 2) ** 2 + (xx - s / 2) ** 2)
        disc = (r < 235).astype(np.float32)
        bright = 0.55 + 0.12 * self.z[pid]
        base = np.array([0.80, 0.38, 0.16], np.float32) * bright
        img = base[None, None, :] * (1 - 0.35 * (r / 235) ** 2)[..., None]
        od = np.exp(-(((yy - s / 2) ** 2 + (xx - s / 2 - 70) ** 2) / (2 * 22 ** 2)))
        img = img + 0.35 * od[..., None] * np.array([1.0, 0.9, 0.5], np.float32)
        for _ in range(6):                      # a few dark vessel arcs
            ph, amp = rng.uniform(0, 6), rng.uniform(20, 60)
            ys = s / 2 + amp * np.sin(np.linspace(0, 3, s) + ph) + rng.uniform(-80, 80)
            for xi in range(60, s - 60):
                yi = int(np.clip(ys[xi], 2, s - 3))
                img[yi - 1:yi + 2, xi] *= 0.6
        img = img * disc[..., None] + rng.normal(0, 0.01, img.shape)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
