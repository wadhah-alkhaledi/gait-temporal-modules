"""Random versus time-separated enrollment-test division (Table 5; Section 3.1).

Trains one encoder as in compare_encoders.py and scores the same trained model with two divisions:
  random  each evaluation subject's samples divided 50/50 at random (as in the main comparison)
  file    enrollment drawn at random from the subject's training-file samples (same number as in the
          random division), test = all of the subject's test-file samples. On WhuGAIT, Zou et al. put the
          first 90% of each subject's samples (in time) in the training file and the last 10% in the
          test file, so this division is time-separated.
Scoring: Euclidean, SVM (original setting), SVM (standardized); the SVM impostor draws are the same for
both divisions. For CNN-BiMamba, the share of test samples that overlap an enrollment sample of the same
subject (>= 32 consecutive identical time points, all six channels) is also computed.

Example:
  python experiments/division_check.py --arch cnn_bimamba --seed 0 --dataset whugait \
      --data "data/WhuGAIT/Dataset #1" --out runs/division_whugait_cnn_bimamba_seed0.json
"""
from __future__ import annotations

import argparse
import time

import common as C
from metrics import eer_euclidean_protocol, overlap_share, score_divisions, split_by_recording, split_random
from training import encode_in_chunks, train_triplet_encoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--dataset", required=True, choices=["whugait", "ouisir"])
    ap.add_argument("--sampler", default="random", choices=["random", "pk"])
    a = ap.parse_args()
    d = C.prepare_open_set(a.dataset, a.data, a.n_eval, with_source=True)
    dev = C.device()
    t0 = time.time()
    model = train_triplet_encoder(C.encoder_factory(a.arch, a.backend), d["Xdev"], d["ydev"], dev,
                                  a.epochs, a.batch, a.seed, a.sampler)
    minutes = (time.time() - t0) / 60
    z_eval = encode_in_chunks(model, d["Xeval"], dev)
    z_dev = encode_in_chunks(model, d["Xdev"], dev)
    res = dict(dataset=a.dataset, sampler=a.sampler, arch=a.arch, seed=a.seed, minutes=round(minutes, 2),
               gpu=C.gpu_name(dev), n_dev_subjects=d["n_dev_subjects"], n_eval_subjects=d["n_eval_subjects"])
    # Euclidean EER of the main-comparison scorer; equals random_eer_euclid below
    res["protocol_eer_euclid"] = eer_euclidean_protocol(z_eval, d["yeval"], a.seed)[0]
    for scheme in ("random", "file"):
        en, te = (split_random(d["yeval"], a.seed) if scheme == "random"
                  else split_by_recording(d["yeval"], d["source_eval"], a.seed))
        e, o, s, n = score_divisions(z_eval, z_dev, en, te, a.seed)
        res.update({f"{scheme}_eer_euclid": e, f"{scheme}_eer_svm_original": o, f"{scheme}_eer_svm_scaled": s,
                    f"{scheme}_n_trials": n, f"{scheme}_n_enrol": int(sum(len(v) for v in en.values())),
                    f"{scheme}_n_test": int(sum(len(v) for v in te.values()))})
        if a.arch == "cnn_bimamba":
            res[f"{scheme}_overlap_share"] = overlap_share(d["Wraw_eval"], en, te)
    C.write_json(res, a.out)
    msg = " | ".join(f"{sc}: E {res[sc + '_eer_euclid']*100:.2f} SO {res[sc + '_eer_svm_original']*100:.2f} "
                     f"SS {res[sc + '_eer_svm_scaled']*100:.2f}" for sc in ("random", "file"))
    print(f"RESULT {a.dataset} {a.arch} seed={a.seed} ({minutes:.1f} min): {msg}", flush=True)


if __name__ == "__main__":
    main()
