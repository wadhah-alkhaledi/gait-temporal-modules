"""Equal error rate, scoring and enrollment-test divisions (Sections 3.1 and 3.4 of the article).

Scoring of a test sample against a claimed subject:
  Euclidean          negative Euclidean distance to the centroid of the subject's enrolled embeddings
  SVM, original      per-subject binary SVM (RBF, gamma = 1.0, C = 1) on unstandardized embeddings;
                     positives: the subject's enrolled embeddings, negatives: 500 development embeddings
  SVM, standardized  the same SVM with the embeddings standardized by its own training set and
                     gamma = 'scale'
All genuine and impostor scores of a run are pooled into one EER.

Two implementations of the trials are used, as in the experiments of the article:
  evaluate_protocol  random 50/50 division drawn inside the scorer, with the enrollment division and
                     the SVM impostor draws taken from one generator seeded with the run's seed
                     (Tables 2, 3, 7 and 9; experiments/compare_encoders.py)
  score_divisions    any given division (random, time-separated, overlap-free); SVM impostor draws from
                     a generator seeded with seed + 1000, the same for every division
                     (Tables 5, 6, 8 and 10)
"""
from __future__ import annotations

import numpy as np

MIN_SHARED = 32   # consecutive identical time points (all six channels) that make two samples overlap


# --------------------------------------------------------------------------- EER

def equal_error_rate(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """EER (as a fraction) and its threshold. Every score is a candidate threshold; the EER is taken
    where FAR and FRR cross, with linear interpolation between the two nearest thresholds.
    y_true: 1 = genuine, 0 = impostor; higher scores mean more likely genuine."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if y_true.shape != scores.shape:
        raise ValueError(f"y_true shape {y_true.shape} != scores shape {scores.shape}")
    if y_true.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("labels and finite scores must be one-dimensional")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("y_true must be binary (0/1)")
    n_genuine = (y_true == 1).sum()
    n_impostor = (y_true == 0).sum()
    if n_genuine == 0 or n_impostor == 0:
        raise ValueError("at least one genuine and one impostor score are needed")

    scores = scores.astype(float)
    thresholds = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))
    genuine_scores = np.sort(scores[y_true == 1])
    impostor_scores = np.sort(scores[y_true == 0])
    frr = np.searchsorted(genuine_scores, thresholds, side="left") / n_genuine          # genuine below t
    far = 1.0 - np.searchsorted(impostor_scores, thresholds, side="left") / n_impostor  # impostor at or above t

    diff = far - frr
    idx = int(np.flatnonzero(diff <= 0)[0])
    if diff[idx] == 0:
        return float((far[idx] + frr[idx]) / 2.0), float(thresholds[idx])
    i0, i1 = idx - 1, idx
    x0, x1 = diff[i0], diff[i1]
    frac = 0.0 if x1 == x0 else -x0 / (x1 - x0)
    far_i = far[i0] + frac * (far[i1] - far[i0])
    frr_i = frr[i0] + frac * (frr[i1] - frr[i0])
    thr = thresholds[i0] + frac * (thresholds[i1] - thresholds[i0])
    return float((far_i + frr_i) / 2.0), float(thr)


# --------------------------------------------------------------------------- random division, scored as in the protocol

def _random_halves(yeval: np.ndarray, rng: np.random.Generator, enrollment_frac: float = 0.5):
    enroll, test = {}, {}
    for s in sorted(set(yeval.tolist())):
        idx = np.where(yeval == s)[0]
        rng.shuffle(idx)
        n_enroll = max(1, int(len(idx) * enrollment_frac))
        enroll[s], test[s] = idx[:n_enroll], idx[n_enroll:]
    return enroll, test


def eer_euclidean_protocol(z_eval: np.ndarray, yeval: np.ndarray, seed: int):
    """Euclidean scoring with the random division. Returns (eer, n_trials)."""
    enroll, test = _random_halves(yeval, np.random.default_rng(seed))
    subs = sorted(enroll)
    cent = {s: z_eval[enroll[s]].mean(axis=0) for s in subs}
    scores, labels = [], []
    for s in subs:
        for idx in test[s]:
            z = z_eval[idx]
            scores.append(-np.linalg.norm(z - cent[s])); labels.append(1)
            for o in subs:
                if o != s:
                    scores.append(-np.linalg.norm(z - cent[o])); labels.append(0)
    return equal_error_rate(np.array(labels), np.array(scores))[0], len(scores)


def eer_svm_protocol(z_eval: np.ndarray, yeval: np.ndarray, z_dev: np.ndarray, seed: int,
                     standardized: bool, n_dev_impostors: int = 500):
    """Per-subject SVM scoring with the random division; the division and the impostor draws come from
    one generator seeded with `seed`. Returns (eer, n_trials)."""
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    enroll, test = _random_halves(yeval, rng)
    subs = sorted(enroll)
    dev_idx = np.arange(len(z_dev))
    pool = min(len(dev_idx), n_dev_impostors)
    scores, labels = [], []
    for s in subs:
        pos = z_eval[enroll[s]]
        neg = z_dev[rng.choice(dev_idx, size=pool, replace=False)]
        X = np.concatenate([pos, neg]); y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        if standardized:
            st = StandardScaler().fit(X)
            clf = SVC(kernel="rbf", gamma="scale").fit(st.transform(X), y)
            for o in subs:
                v = clf.decision_function(st.transform(z_eval[test[o]]))
                scores.extend(v.tolist()); labels.extend([1 if o == s else 0] * len(v))
        else:
            clf = SVC(kernel="rbf", gamma=1.0).fit(X, y)
            for idx in test[s]:
                scores.append(clf.decision_function(z_eval[idx].reshape(1, -1))[0]); labels.append(1)
            for o in subs:
                if o != s:
                    for idx in test[o]:
                        scores.append(clf.decision_function(z_eval[idx].reshape(1, -1))[0]); labels.append(0)
    return equal_error_rate(np.array(labels), np.array(scores))[0], len(scores)


def evaluate_protocol(z_eval: np.ndarray, yeval: np.ndarray, z_dev: np.ndarray, seed: int) -> dict:
    """The three scoring methods on the random division (fractions)."""
    e, n = eer_euclidean_protocol(z_eval, yeval, seed)
    o, n_svm = eer_svm_protocol(z_eval, yeval, z_dev, seed, standardized=False)
    s, _ = eer_svm_protocol(z_eval, yeval, z_dev, seed, standardized=True)
    return dict(eer_euclid=e, eer_svm_original=o, eer_svm_scaled=s, n_trials=n, n_trials_svm=n_svm)


# --------------------------------------------------------------------------- divisions for the checks

def split_random(yeval: np.ndarray, seed: int):
    """Random 50/50 division of each evaluation subject's samples (the same division as above)."""
    return _random_halves(yeval, np.random.default_rng(seed))


def split_by_recording(yeval: np.ndarray, source: np.ndarray, seed: int):
    """Time-separated division: enrollment drawn at random from the subject's training-file samples (as
    many as in the random division), test = all of the subject's test-file samples."""
    rng = np.random.default_rng(seed)
    enroll, test = {}, {}
    for s in sorted(set(yeval.tolist())):
        idx = np.where(yeval == s)[0]
        tr, te = idx[source[idx] == 0], idx[source[idx] == 1]
        n = min(len(tr), max(1, int(len(idx) * 0.5)))
        enroll[s] = rng.permutation(tr)[:n]
        test[s] = te
    return enroll, test


def overlap_flags(E: np.ndarray, T: np.ndarray, min_shared: int = MIN_SHARED) -> np.ndarray:
    """For each test sample in T (n, C, L): True if it shares at least min_shared consecutive time points,
    identical in all channels, with an enrollment sample in E, for any shift in either direction."""
    L = T.shape[2]
    hit = np.zeros(len(T), bool)
    eb = {E[i].tobytes() for i in range(len(E))}
    for j in range(len(T)):
        if T[j].tobytes() in eb:
            hit[j] = True
    for k in range(1, L - min_shared + 1):
        m = L - k
        head = {E[i, :, :m].tobytes() for i in range(len(E))}
        tail = {E[i, :, k:].tobytes() for i in range(len(E))}
        for j in range(len(T)):
            if not hit[j] and (T[j, :, k:].tobytes() in head or T[j, :, :m].tobytes() in tail):
                hit[j] = True
    return hit


def overlap_share(W: np.ndarray, enroll: dict, test: dict, min_shared: int = MIN_SHARED) -> float:
    """Share of test samples that overlap an enrollment sample of the same subject (raw samples W)."""
    hits = sum(int(overlap_flags(W[enroll[s]], W[test[s]], min_shared).sum()) for s in enroll)
    n = sum(len(test[s]) for s in enroll)
    return hits / max(n, 1)


def remove_overlapping(W: np.ndarray, enroll: dict, test: dict, min_shared: int = MIN_SHARED) -> dict:
    """Test samples of each subject without those that overlap one of the subject's enrollment samples."""
    return {s: test[s][~overlap_flags(W[enroll[s]], W[test[s]], min_shared)] for s in enroll}


def score_divisions(z_eval: np.ndarray, z_dev: np.ndarray, enroll: dict, test: dict, seed: int,
                    n_dev_impostors: int = 500):
    """The three scoring methods for a given division. Every subject in `enroll` is a claimed identity;
    subjects without test samples contribute no genuine trials. Returns (eer_euclid, eer_svm_original,
    eer_svm_scaled, n_trials), EERs as fractions."""
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    subs = sorted(enroll)
    tsubs = [s for s in subs if len(test[s]) > 0]
    cent = {s: z_eval[enroll[s]].mean(axis=0) for s in subs}
    sc, lb = [], []
    for s in tsubs:
        zt = z_eval[test[s]]
        for o in subs:
            d = np.linalg.norm(zt - cent[o], axis=1)
            sc.extend((-d).tolist()); lb.extend([1 if o == s else 0] * len(d))
    eer_e, n_e = equal_error_rate(np.array(lb), np.array(sc))[0], len(sc)
    out = {}
    for name in ("original", "scaled"):
        rng = np.random.default_rng(seed + 1000)
        pool = min(len(z_dev), n_dev_impostors)
        sc, lb = [], []
        for s in subs:
            pos = z_eval[enroll[s]]
            neg = z_dev[rng.choice(len(z_dev), size=pool, replace=False)]
            X = np.concatenate([pos, neg]); y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
            if name == "original":
                clf = SVC(kernel="rbf", gamma=1.0).fit(X, y); tf = lambda a: a
            else:
                st = StandardScaler().fit(X); clf = SVC(kernel="rbf", gamma="scale").fit(st.transform(X), y); tf = st.transform
            for o in tsubs:
                v = clf.decision_function(tf(z_eval[test[o]]))
                sc.extend(v.tolist()); lb.extend([1 if o == s else 0] * len(v))
        out[name] = equal_error_rate(np.array(lb), np.array(sc))[0]
    return eer_e, out["original"], out["scaled"], n_e
