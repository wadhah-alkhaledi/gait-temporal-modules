"""Encoder comparison under the open-set protocol (Tables 2, 3 and 9; Figure 1).

Trains one encoder with one seed on the development subjects of WhuGAIT (98/20 subjects) or OU-ISIR
(521/224 subjects) and scores the evaluation subjects with the random 50/50 enrollment-test division:
Euclidean, SVM (original setting) and SVM (standardized). EERs are written as fractions.

  WhuGAIT: --sampler random (as in the article)
  OU-ISIR: --sampler pk (Table 3) or --sampler random (Table 9)
  --no-pooling: 128-step variant (Table 7); see sequence_length.py

Example:
  python experiments/compare_encoders.py --arch cnn_bimamba --seed 0 --dataset whugait \
      --data "data/WhuGAIT/Dataset #1" --out runs/whugait_cnn_bimamba_seed0.json
"""
from __future__ import annotations

import argparse
import time

import common as C
from metrics import evaluate_protocol
from training import encode_in_chunks, train_triplet_encoder
from encoders import encoder_params


def run(arch, seed, dataset, data, sampler="random", epochs=30, batch=64, backend="fast", pooling=True, n_eval=None):
    d = C.prepare_open_set(dataset, data, n_eval)
    dev = C.device()
    steps = None if pooling else 128
    t0 = time.time()
    model = train_triplet_encoder(C.encoder_factory(arch, backend, steps, pooling), d["Xdev"], d["ydev"], dev,
                                  epochs, batch, seed, sampler)
    minutes = (time.time() - t0) / 60
    chunk = None if pooling else 256   # 128-step embeddings are computed in chunks to fit in GPU memory
    z_eval = encode_in_chunks(model, d["Xeval"], dev, chunk)
    z_dev = encode_in_chunks(model, d["Xdev"], dev, chunk)
    scores = evaluate_protocol(z_eval, d["yeval"], z_dev, seed)
    res = dict(dataset=dataset, sampler=sampler, arch=arch, seed=seed, epochs=epochs, batch=batch, backend=backend,
               params_encoder=encoder_params(model), params_total=sum(p.numel() for p in model.parameters()),
               eer_euclid=scores["eer_euclid"], eer_svm_original=scores["eer_svm_original"],
               eer_svm_scaled=scores["eer_svm_scaled"], n_trials=scores["n_trials"], n_trials_svm=scores["n_trials_svm"],
               minutes=round(minutes, 2), n_dev_subjects=d["n_dev_subjects"], n_eval_subjects=d["n_eval_subjects"],
               gpu=C.gpu_name(dev))
    if not pooling:
        res.update(temporal_steps=128, cnn_pooling="removed")
    return res


def main(pooling_default=True):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--dataset", required=True, choices=["whugait", "ouisir"])
    ap.add_argument("--sampler", default="random", choices=["random", "pk"])
    ap.add_argument("--no-pooling", action="store_true", help="remove the front-end max pooling (128-step variant)")
    a = ap.parse_args()
    pooling = pooling_default and not a.no_pooling
    res = run(a.arch, a.seed, a.dataset, a.data, a.sampler, a.epochs, a.batch, a.backend, pooling, a.n_eval)
    C.write_json(res, a.out)
    print(f"RESULT {a.dataset} {a.sampler} {a.arch} seed={a.seed}: Euclidean {res['eer_euclid']*100:.2f}% | "
          f"SVM original {res['eer_svm_original']*100:.2f}% | SVM standardized {res['eer_svm_scaled']*100:.2f}% | "
          f"{res['minutes']:.1f} min | encoder parameters {res['params_encoder']:,}")


if __name__ == "__main__":
    main()
