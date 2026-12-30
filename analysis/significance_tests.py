"""Statistical analysis (Section 3.5 of the article).

For each set of runs and each scoring method, CNN-BiMamba is compared with each of the other six
encoders on the same seeds:
  - paired t-test (two-sided)
  - Wilcoxon signed-rank test (two-sided) on the paired differences rounded to six decimals; exact null
    distribution when no difference is zero or tied, otherwise the normal approximation
  - Holm-Bonferroni adjustment of each test's six p-values
  - a difference is significant only when both adjusted p-values are below 0.05
  - Cohen's d for paired samples = mean(other - BiMamba) / SD(other - BiMamba), with a 95% confidence
    interval from the noncentral t distribution
Other modes: --published (one-sample tests against published EERs) and --scoring (CNN-BiMamba's
scoring methods compared on the same trained models).

Input: a CSV of per-seed results with the columns arch, seed and the EER columns (in %, or fractions
with --fractions), optionally filtered by column values.

Examples:
  python analysis/significance_tests.py results/whugait_main_10seeds.csv whugait_tests.csv
  python analysis/significance_tests.py results/ouisir_main.csv ouisir_pk_tests.csv --filter sampler=pk
  python analysis/significance_tests.py results/whugait_main_10seeds.csv whugait_published.csv \
      --metrics eer_euclid --published 3.42,9.62
  python analysis/significance_tests.py results/ouisir_overlap_free.csv overlap_tests.csv \
      --metrics nooverlap_eer_euclid,nooverlap_eer_svm_scaled
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats, optimize

ARCHS = ["cnn_bimamba", "cnn_bimamba_tied", "cnn_mamba_uni", "cnn_gru", "cnn_lstm", "cnn_transformer", "cnn_bilstm"]
REF = "cnn_bimamba"


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, ps[j] * (len(ps) - i)))
        adj[j] = running
    return adj


def wilcoxon_p(diff):
    d = np.round(np.asarray(diff, float), 6)
    nonzero = d[d != 0]
    exact = len(nonzero) == len(d) and len(np.unique(np.abs(nonzero))) == len(nonzero)
    method = "exact" if exact else "approx"
    try:
        return stats.wilcoxon(d, alternative="two-sided", method=method).pvalue
    except ValueError:
        return stats.wilcoxon(d, alternative="two-sided", method="asymptotic").pvalue


def cohens_d_ci(diff, level=0.95):
    diff = np.asarray(diff, float)
    n = len(diff)
    d = diff.mean() / diff.std(ddof=1)
    t_obs = d * np.sqrt(n)
    df = n - 1
    lo_q, hi_q = (1 + level) / 2, (1 - level) / 2

    def solve(q):
        f = lambda nc: stats.nct.cdf(t_obs, df, nc) - q
        width = 2.0
        while True:
            a, b = t_obs - width, t_obs + width
            fa, fb = f(a), f(b)
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                return optimize.brentq(f, a, b) / np.sqrt(n)
            width *= 1.5

    return d, solve(lo_q), solve(hi_q)


def compare(df, set_name, metrics):
    rows = []
    for metric in metrics:
        ref = df[df.arch == REF].set_index("seed")[metric]
        block = []
        for arch in [a for a in ARCHS if a != REF and a in set(df.arch)]:
            other = df[df.arch == arch].set_index("seed")[metric]
            seeds = ref.index.intersection(other.index).sort_values()
            r, o = ref.loc[seeds].to_numpy(float), other.loc[seeds].to_numpy(float)
            diff = o - r
            d, lo, hi = cohens_d_ci(diff)
            block.append(dict(set=set_name, metric=metric, vs=arch, n=len(seeds),
                              ref_mean=r.mean(), ref_sd=r.std(ddof=1), other_mean=o.mean(), other_sd=o.std(ddof=1),
                              diff=diff.mean(), d=d, d_ci_low=lo, d_ci_high=hi,
                              t_p=stats.ttest_rel(r, o).pvalue, w_p=wilcoxon_p(diff),
                              bimamba_lower=int((diff > 0).sum())))
        t_adj = holm([b["t_p"] for b in block])
        w_adj = holm([b["w_p"] for b in block])
        for b, ta, wa in zip(block, t_adj, w_adj):
            b.update(t_holm=ta, w_holm=wa, sig_both=bool(ta < 0.05 and wa < 0.05))
        rows.extend(block)
    return pd.DataFrame(rows)


def one_sample(df, set_name, metrics, published):
    """Each encoder against a published EER treated as a fixed value: one-sample t-test and
    one-sample Wilcoxon signed-rank test (differences rounded to six decimals)."""
    rows = []
    for metric in metrics:
        for arch in [a for a in ARCHS if a in set(df.arch)]:
            x = df[df.arch == arch].sort_values("seed")[metric].to_numpy(float)
            for value in published:
                r = stats.ttest_1samp(x, value)
                rows.append(dict(set=set_name, metric=metric, arch=arch, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                                 published=value, t=r.statistic, t_p=r.pvalue, w_p=wilcoxon_p(x - value),
                                 sig_both=bool(r.pvalue < 0.05 and wilcoxon_p(x - value) < 0.05)))
    return pd.DataFrame(rows)


def scoring_pairs(df, set_name, metrics):
    """CNN-BiMamba: the scoring methods compared on the same trained models (paired t and Wilcoxon)."""
    b = df[df.arch == REF].sort_values("seed")
    rows = []
    for i, x in enumerate(metrics):
        for y in metrics[i + 1:]:
            r = stats.ttest_rel(b[x], b[y])
            rows.append(dict(set=set_name, first=x, second=y, n=len(b), mean_first=b[x].mean(), mean_second=b[y].mean(),
                             t=r.statistic, t_p=r.pvalue, w_p=wilcoxon_p(b[x].to_numpy(float) - b[y].to_numpy(float))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_csv")
    ap.add_argument("out_csv")
    ap.add_argument("--set", default="results")
    ap.add_argument("--filter", nargs="*", default=[])
    ap.add_argument("--fractions", action="store_true", help="EER columns are fractions; multiply by 100")
    ap.add_argument("--metrics", default="eer_euclid,eer_svm_original,eer_svm_scaled")
    ap.add_argument("--published", default="", help="comma-separated published EERs (%%) for one-sample tests")
    ap.add_argument("--scoring", action="store_true", help="compare CNN-BiMamba's scoring methods instead")
    a = ap.parse_args()
    metrics = a.metrics.split(",")
    df = pd.read_csv(a.results_csv)
    for f in a.filter:
        col, val = f.split("=", 1)
        df = df[df[col].astype(str) == val]
    if a.fractions:
        df[metrics] = df[metrics] * 100
    if a.published:
        out = one_sample(df, a.set, metrics, [float(v) for v in a.published.split(",")])
        out.to_csv(a.out_csv, index=False)
        print(out.round(4).to_string(index=False))
        return
    if a.scoring:
        out = scoring_pairs(df, a.set, metrics)
        out.to_csv(a.out_csv, index=False)
        print(out.round(4).to_string(index=False))
        return
    out = compare(df, a.set, metrics)
    out.to_csv(a.out_csv, index=False)
    for _, r in out.iterrows():
        print(f"{r['set']} {r['metric']:15s} vs {r['vs']:17s} n={r['n']} diff={r['diff']:+.2f} d={r['d']:.2f} "
              f"[{r['d_ci_low']:.2f}, {r['d_ci_high']:.2f}] t_holm={r['t_holm']:.3f} w_holm={r['w_holm']:.3f} sig={r['sig_both']}")


if __name__ == "__main__":
    main()
