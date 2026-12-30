"""Shared setup of the experiments: paths, data preparation, encoder construction and output."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch

from data import EVAL_SUBJECTS, load_dataset
from encoders import build_encoder, encoder_params, extend_positional_encoding, remove_pooling
from preprocessing import ChannelNormalizer
from training import make_open_set_split


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_name(dev: str) -> str:
    return torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"


def encoder_factory(arch: str, backend: str, steps: int | None = None, pooling: bool = True):
    """Function that builds the encoder; called by train_triplet_encoder after the seed is set.
    steps: length of the sequence seen by the temporal module (extends the Transformer's positional table)."""
    def build():
        m = build_encoder(arch, backend)
        if not pooling:
            remove_pooling(m)
        if steps is not None:
            extend_positional_encoding(m, steps)
        return m
    return build


def prepare_open_set(dataset: str, root: str, n_eval: int | None = None, with_source: bool = False) -> dict:
    """Pooled samples, development / evaluation subjects (seed 0) and channel standardization fitted on the
    development subjects."""
    loaded = load_dataset(dataset, root, with_source=with_source)
    W, y = loaded[0], loaded[1]
    n_eval = EVAL_SUBJECTS[dataset] if n_eval is None else n_eval
    dev_mask, eval_mask, dev_s, eval_s = make_open_set_split(y, n_eval_subjects=n_eval, seed=0)
    norm = ChannelNormalizer()
    d = dict(Xdev=norm.fit_transform(W[dev_mask]), Xeval=norm.transform(W[eval_mask]),
             ydev=y[dev_mask], yeval=y[eval_mask], Wraw_eval=W[eval_mask],
             n_dev_subjects=len(dev_s), n_eval_subjects=len(eval_s))
    if with_source:
        d["source_eval"] = loaded[2][eval_mask]
    return d


def add_common_args(ap, dataset_required: bool = True):
    ap.add_argument("--arch", required=True, help="encoder: cnn_bimamba, cnn_bimamba_tied, cnn_mamba_uni, cnn_gru, cnn_lstm, cnn_transformer, cnn_bilstm")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="output JSON file")
    ap.add_argument("--data", required=True, help="dataset root folder")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--backend", default="fast", choices=["fast", "minimal"],
                    help="Mamba backend: 'fast' = mamba-ssm CUDA kernels (used for all results), 'minimal' = pure PyTorch")
    ap.add_argument("--n-eval", type=int, default=None, help="number of evaluation subjects (default: as in the article)")


def write_json(res: dict, out: str) -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
