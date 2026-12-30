"""Figure 1: EER of the seven encoders on WhuGAIT and OU-ISIR (P x K batches), Euclidean scoring and
the standardized SVM, mean +/- SD over ten seeds (0-9). Dashed lines: published M-GaitFormer B-SVM EERs.

Usage (from the repository root; both result files hold EER in %):
  python analysis/make_figures.py [results/whugait_main_10seeds.csv] [results/ouisir_main.csv] [Figure1_EER.png]
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

M = ["eer_euclid", "eer_svm_scaled"]
ORDER = ["cnn_bimamba", "cnn_bimamba_tied", "cnn_mamba_uni", "cnn_gru", "cnn_lstm", "cnn_transformer", "cnn_bilstm"]
NAMES = ["BiMamba", "BiMamba (tied)", "Mamba (unidir.)", "GRU", "LSTM", "Transformer", "BiLSTM"]
COL = {"eer_euclid": "#9fb0c2", "eer_svm_scaled": "#1f5fa8"}
REF = {"WhuGAIT": 3.42, "OU-ISIR": 2.90}      # M-GaitFormer, B-SVM (Delgado-Santos et al., 2023)
RED = "#c0392b"


def load(wh_path, ou_path):
    wh = pd.read_csv(wh_path)[["arch", "seed"] + M]
    ou = pd.read_csv(ou_path)
    ou = ou[ou.sampler == "pk"][["arch", "seed"] + M]
    for name, d in (("WhuGAIT", wh), ("OU-ISIR", ou)):
        n = d.groupby("arch").seed.nunique()
        assert (n.loc[ORDER] == 10).all(), f"{name}: expected ten seeds per encoder, got {n.to_dict()}"
    return wh, ou


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def make_figure(wh, ou):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    x = np.arange(len(ORDER)); w = 0.38
    for i, (ax, (dname, d)) in enumerate(zip(axes, [("WhuGAIT", wh), ("OU-ISIR", ou)])):
        g = d.groupby("arch")[M]
        m, s = g.mean().loc[ORDER], g.std(ddof=1).loc[ORDER]
        for k, c in enumerate(M):
            ax.bar(x + (k - 0.5) * w, m[c].values, w, color=COL[c], yerr=s[c].values,
                   error_kw=dict(elinewidth=0.8, capsize=2, capthick=0.8, ecolor="#333333"))
        ax.axhline(REF[dname], ls="--", lw=0.9, color=RED, zorder=0)
        ax.text(-0.5, REF[dname] + 0.07, f"{REF[dname]:.2f}%", ha="left", va="bottom", fontsize=7, color=RED)
        ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(f"{dname} ({'98/20' if dname == 'WhuGAIT' else '521/224'} subjects)")
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.text(-0.12 if i == 0 else -0.08, 1.02, "ab"[i], transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    axes[0].set_ylabel("EER (%)")
    axes[0].set_ylim(0, 4.8)
    axes[1].tick_params(labelleft=False)
    handles = [Patch(color=COL["eer_euclid"], label="Euclidean"),
               Patch(color=COL["eer_svm_scaled"], label="SVM, standardized"),
               Line2D([], [], ls="--", lw=0.9, color=RED, label="M-GaitFormer, B-SVM (published)")]
    axes[1].legend(handles=handles, loc="upper left", frameon=False, fontsize=7)
    fig.subplots_adjust(wspace=0.12)
    return fig


if __name__ == "__main__":
    args = sys.argv[1:]
    wh_path = args[0] if len(args) > 0 else "results/whugait_main_10seeds.csv"
    ou_path = args[1] if len(args) > 1 else "results/ouisir_main.csv"
    out = args[2] if len(args) > 2 else "Figure1_EER.png"
    style()
    fig = make_figure(*load(wh_path, ou_path))
    fig.savefig(out)
    plt.close(fig)
