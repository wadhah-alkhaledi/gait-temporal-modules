"""Random division with overlapping test samples removed (Tables 6 and 10; Section 3.1).

Trains one encoder as in compare_encoders.py and scores the same trained model three times:
  random                the random 50/50 division of the main comparison
  nooverlap             the same enrollment samples; every test sample that shares >= 32 consecutive
                        identical time points (all six channels) with an enrollment sample of the same
                        subject is removed. Subjects left without test samples remain claimed identities
                        (impostor trials) but give no genuine trials.
  nooverlap_restricted  as nooverlap, with the claimed identities restricted to the subjects that keep
                        at least one test sample
Scoring: Euclidean, SVM (original setting), SVM (standardized); the SVM impostor draws are the same in
all three evaluations.

Example:
  python experiments/overlap_check.py --arch cnn_bimamba --seed 0 --dataset ouisir --sampler pk \
      --data data/OU-ISIR --out runs/overlap_ouisir_cnn_bimamba_seed0.json
"""
from __future__ import annotations

import argparse
import time

import common as C
from metrics import eer_euclidean_protocol, overlap_share, remove_overlapping, score_divisions, split_random
from training import encode_in_chunks, train_triplet_encoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap)
    ap.add_argument("--dataset", required=True, choices=["whugait", "ouisir"])
    ap.add_argument("--sampler", default="pk", choices=["random", "pk"])
    a = ap.parse_args()
    d = C.prepare_open_set(a.dataset, a.data, a.n_eval)
    dev = C.device()
    t0 = time.time()
    model = train_triplet_encoder(C.encoder_factory(a.arch, a.backend), d["Xdev"], d["ydev"], dev,
                                  a.epochs, a.batch, a.seed, a.sampler)
    minutes = (time.time() - t0) / 60
    z_eval = encode_in_chunks(model, d["Xeval"], dev)
    z_dev = encode_in_chunks(model, d["Xdev"], dev)
    W = d["Wraw_eval"]
    res = dict(dataset=a.dataset, sampler=a.sampler, arch=a.arch, seed=a.seed, minutes=round(minutes, 2),
               n_dev_subjects=d["n_dev_subjects"], n_eval_subjects=d["n_eval_subjects"], gpu=C.gpu_name(dev))
    res["protocol_eer_euclid"] = eer_euclidean_protocol(z_eval, d["yeval"], a.seed)[0]
    enroll, test = split_random(d["yeval"], a.seed)
    test_clean = remove_overlapping(W, enroll, test)
    keep = [s for s in enroll if len(test_clean[s]) > 0]
    schemes = (("random", enroll, test), ("nooverlap", enroll, test_clean),
               ("nooverlap_restricted", {s: enroll[s] for s in keep}, {s: test_clean[s] for s in keep}))
    for scheme, en, te in schemes:
        e, o, s, n = score_divisions(z_eval, z_dev, en, te, a.seed)
        res.update({f"{scheme}_eer_euclid": e, f"{scheme}_eer_svm_original": o, f"{scheme}_eer_svm_scaled": s,
                    f"{scheme}_n_trials": n, f"{scheme}_n_test": int(sum(len(v) for v in te.values())),
                    f"{scheme}_n_subjects_with_test": int(sum(len(v) > 0 for v in te.values())),
                    f"{scheme}_n_claimed": len(en), f"{scheme}_overlap_share": overlap_share(W, en, te)})
    res["n_enrol"] = int(sum(len(v) for v in enroll.values()))
    C.write_json(res, a.out)
    msg = " | ".join(f"{sc}: E {res[sc + '_eer_euclid']*100:.2f} SO {res[sc + '_eer_svm_original']*100:.2f} "
                     f"SS {res[sc + '_eer_svm_scaled']*100:.2f} (claimed {res[sc + '_n_claimed']}, test {res[sc + '_n_test']})"
                     for sc, _, _ in schemes)
    print(f"RESULT {a.dataset} {a.arch} seed={a.seed} ({minutes:.1f} min): {msg}", flush=True)


if __name__ == "__main__":
    main()
