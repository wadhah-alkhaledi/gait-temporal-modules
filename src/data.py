"""Dataset loaders.

WhuGAIT (Dataset #1) and OU-ISIR are read from the pre-segmented files released by Zou et al.
(2020): six channels (acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z), 128 time points per sample, one
sample per row, with a training file and a test file that share the same subjects. The two files
are pooled; the subject split is made afterwards (src/training.py, make_open_set_split).

  WhuGAIT layout  <root>/<split>/Inertial Signals/<split>_acc_x.txt ... and <root>/<split>/y_<split>.txt
  OU-ISIR layout  <root>/<split>/**/*acc_x*.txt ...                  and <root>/<split>/<split>_y.txt

NJUPT Datasets II and III are continuous recordings, one CSV file per subject in a train and a
test folder (IEEE DataPort release).
"""
from __future__ import annotations

import glob
import os

import numpy as np

CHANNELS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
EVAL_SUBJECTS = {"whugait": 20, "ouisir": 224}


def _load_whugait_split(root: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    chans = [np.loadtxt(f"{root}/{split}/Inertial Signals/{split}_{c}.txt", dtype=np.float32) for c in CHANNELS]
    windows = np.stack(chans, axis=1)
    labels = np.loadtxt(f"{root}/{split}/y_{split}.txt", dtype=np.int64)
    assert windows.shape[0] == labels.shape[0]
    return windows, labels


def _load_ouisir_split(root: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    chans = []
    for c in CHANNELS:
        f = sorted(glob.glob(f"{root}/{split}/**/*{c}*.txt", recursive=True))
        if not f:
            raise FileNotFoundError(f"no *{c}*.txt under {root}/{split}")
        chans.append(np.loadtxt(f[0], dtype=np.float32))
    windows = np.stack(chans, axis=1)
    yf = sorted(glob.glob(f"{root}/{split}/y_{split}.txt") + glob.glob(f"{root}/{split}/{split}_y.txt"))
    if not yf:
        raise FileNotFoundError(f"no label file in {root}/{split}")
    labels = np.loadtxt(yf[0], dtype=np.int64)
    assert windows.shape[0] == labels.shape[0], (split, windows.shape, labels.shape)
    return windows, labels


def load_dataset(name: str, root: str, with_source: bool = False):
    """Pooled samples of the training and test files.

    Returns windows (N, 6, 128) float32 and subject labels (N,) int64; with with_source=True also
    source (N,), 0 for samples from the training file and 1 for samples from the test file."""
    loader = {"whugait": _load_whugait_split, "ouisir": _load_ouisir_split}[name]
    ws, ys, src = [], [], []
    for k, split in enumerate(("train", "test")):
        w, y = loader(root, split)
        ws.append(w); ys.append(y); src.append(np.full(len(y), k))
    windows, labels = np.concatenate(ws), np.concatenate(ys)
    return (windows, labels, np.concatenate(src)) if with_source else (windows, labels)


NJUPT_FOLDERS = {"njupt2": "Dataset_II", "njupt3": "Dataset_III"}
NJUPT_COLUMNS = ["accx", "accy", "accz", "gyrx", "gyry", "gyrz"]


def load_njupt(root: str, name: str, filter_fn) -> dict[int, dict[str, np.ndarray]]:
    """NJUPT Dataset II ('njupt2', hand) or III ('njupt3', waist): {subject: {'train': (6, T), 'test': (6, T)}},
    each recording passed through filter_fn. Subjects without both recordings are dropped."""
    import pandas as pd
    base = glob.glob(f"{root}/{NJUPT_FOLDERS[name]}/**/train", recursive=True)[0].rsplit("/train", 1)[0]
    raw: dict[int, dict[str, np.ndarray]] = {}
    for split in ("train", "test"):
        for f in glob.glob(f"{base}/{split}/*.csv"):
            sid = int(os.path.basename(f).split(".")[0])
            x = pd.read_csv(f)[NJUPT_COLUMNS].to_numpy(np.float64).T
            raw.setdefault(sid, {})[split] = filter_fn(x).astype(np.float32)
    return {s: v for s, v in raw.items() if "train" in v and "test" in v}
