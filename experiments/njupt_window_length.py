"""Window length on NJUPT Datasets II (hand) and III (waist) (Table 8; Section 3.1).

Each recording is low-pass filtered (4th-order zero-phase Butterworth, 20 Hz) and cut into windows of
L = 128 or 512 samples.
  development subjects  windows from both recordings, stride 64 samples at every L
  evaluation subjects   enrollment = windows of the training recording, test = windows of the test
                        recording (separate recordings), stride L/2
Subjects: 83 development / 30 evaluation (fixed permutation, seed 0). Training as in compare_encoders.py
with random batches; scoring: Euclidean, SVM (original setting), SVM (standardized).

Example:
  python experiments/njupt_window_length.py --arch cnn_bimamba --seed 0 --dataset njupt2 --window 512 \
      --data data/NJUPT --out runs/njupt2_L512_cnn_bimamba_seed0.json
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import common as C
from data import load_njupt
from encoders import encoder_params
from metrics import score_divisions
from preprocessing import ChannelNormalizer, butterworth_lowpass, sliding_windows
from training import encode_in_chunks, make_open_set_split, train_triplet_encoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--dataset", required=True, choices=["njupt2", "njupt3"])
    ap.add_argument("--window", type=int, required=True, help="window length L in samples (128 or 512)")
    a = ap.parse_args()
    L = a.window
    n_eval = 30 if a.n_eval is None else a.n_eval

    raw = load_njupt(a.data, a.dataset, butterworth_lowpass)
    subjects = np.array(sorted(raw))
    _, _, dev_s, eval_s = make_open_set_split(subjects, n_eval_subjects=n_eval, seed=0)
    Xd, yd = [], []
    for s in sorted(dev_s):
        for sp in ("train", "test"):
            w = sliding_windows(raw[s][sp], window=L, overlap=1 - 64 / L)
            Xd.append(w); yd.append(np.full(len(w), s))
    Xe, ye, src = [], [], []
    for s in sorted(eval_s):
        for k, sp in enumerate(("train", "test")):
            w = sliding_windows(raw[s][sp], window=L, overlap=0.5)
            Xe.append(w); ye.append(np.full(len(w), s)); src.append(np.full(len(w), k))
    Xd, yd, Xe, ye, src = map(np.concatenate, (Xd, yd, Xe, ye, src))
    norm = ChannelNormalizer()
    Xdev = norm.fit_transform(Xd).astype(np.float32)
    Xeval = norm.transform(Xe).astype(np.float32)
    enroll = {s: np.where((ye == s) & (src == 0))[0] for s in sorted(eval_s)}
    test = {s: np.where((ye == s) & (src == 1))[0] for s in sorted(eval_s)}
    enroll = {s: v for s, v in enroll.items() if len(v) and len(test[s])}
    test = {s: test[s] for s in enroll}

    dev = C.device()
    t0 = time.time()
    model = train_triplet_encoder(C.encoder_factory(a.arch, a.backend, steps=L // 4 + 8), Xdev, yd, dev,
                                  a.epochs, a.batch, a.seed, "random")
    minutes = (time.time() - t0) / 60
    z_eval = encode_in_chunks(model, Xeval, dev, chunk=512)
    z_dev = encode_in_chunks(model, Xdev, dev, chunk=512)
    e, o, s, n = score_divisions(z_eval, z_dev, enroll, test, a.seed)
    res = dict(dataset=a.dataset, arch=a.arch, seed=a.seed, window=L, epochs=a.epochs, batch=a.batch,
               minutes=round(minutes, 2), gpu=C.gpu_name(dev), params_encoder=encoder_params(model),
               n_dev_subjects=len(dev_s), n_eval_subjects=len(enroll), n_dev_windows=int(len(Xdev)),
               n_enrol=int(sum(map(len, enroll.values()))), n_test=int(sum(map(len, test.values()))),
               eer_euclid=e, eer_svm_original=o, eer_svm_scaled=s, n_trials=n)
    C.write_json(res, a.out)
    print(f"RESULT {a.dataset} L={L} {a.arch} seed={a.seed}: Euclidean {e*100:.2f}% | SVM original {o*100:.2f}% | "
          f"SVM standardized {s*100:.2f}% | {minutes:.1f} min | dev {len(Xdev)} / enrol {res['n_enrol']} / "
          f"test {res['n_test']} windows", flush=True)


if __name__ == "__main__":
    main()
