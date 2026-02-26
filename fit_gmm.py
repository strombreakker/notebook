"""
GMM Fitting — Parse from folder of CSV files
==============================================
Reads a folder of CSV files, extracts "Duration" and "Area Above Baseline"
from the header line, then fits Gaussian Mixture Models.

Header format expected:
    # Duration: 98.2800 ms, # Area Above Baseline: 320.067947

HOW TO USE:
-----------
1. Set DATA_FOLDER to your folder path
2. Run: python fit_gmm.py
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.mixture import GaussianMixture
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# CONFIGURATION  ← edit this
# ─────────────────────────────────────────────
DATA_FOLDER    = "AuLF_800"   # folder containing all .csv files
MAX_COMPONENTS = 5                    # max GMM components to try
# ─────────────────────────────────────────────


# ── Parse header values from each CSV ────────
def parse_header(filepath):
    """Extract Duration (ms) and Area Above Baseline from comment lines."""
    duration = None
    area     = None
    with open(filepath, "r") as f:
        for line in f:
            if not line.startswith("#"):
                break  # stop at data section
            m = re.search(r"^# Duration:\s*([\d.]+)\s*ms", line)
            if m:
                duration = float(m.group(1))
            m = re.search(r"^# Area Above Baseline:\s*([\d.]+)", line)
            if m:
                area = float(m.group(1))

    if duration is not None and area is not None:
        return duration, area
    else:
        print(f"  WARNING: Could not parse header in {os.path.basename(filepath)}")
        return None, None


# ── Walk through all CSVs in the folder ──────
durations = []
areas     = []
n_files   = 0
n_failed  = 0

csv_files = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")])
print(f"Found {len(csv_files)} CSV files in '{DATA_FOLDER}'\n")

for fname in csv_files:
    fpath = os.path.join(DATA_FOLDER, fname)
    d, a  = parse_header(fpath)
    if d is not None:
        durations.append(d)
        areas.append(a)
        n_files += 1
    else:
        n_failed += 1

dwell_data = np.array(durations)
auc_data   = np.array(areas)

print(f"Successfully parsed: {n_files} files")
if n_failed:
    print(f"Failed to parse:     {n_failed} files")
print(f"\nDuration  — min: {dwell_data.min():.2f}, max: {dwell_data.max():.2f}, "
      f"mean: {dwell_data.mean():.2f} ms")
print(f"Area      — min: {auc_data.min():.2f}, max: {auc_data.max():.2f}, "
      f"mean: {auc_data.mean():.2f}\n")


# ── Fit GMMs and select best by BIC ──────────
def fit_best_gmm(data, label, max_components=MAX_COMPONENTS):
    bic_scores = []
    aic_scores = []
    models     = []

    for n in range(1, max_components + 1):
        gmm = GaussianMixture(n_components=n, random_state=42, n_init=10)
        gmm.fit(data.reshape(-1, 1))
        bic_scores.append(gmm.bic(data.reshape(-1, 1)))
        aic_scores.append(gmm.aic(data.reshape(-1, 1)))
        models.append(gmm)

    best_n   = np.argmin(bic_scores) + 1
    best_gmm = models[best_n - 1]

    # Sort components by mean for consistent reporting
    order   = np.argsort(best_gmm.means_.flatten())
    means   = best_gmm.means_.flatten()[order]
    stds    = np.sqrt(best_gmm.covariances_.flatten())[order]
    weights = best_gmm.weights_[order]

    print(f"{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  {'Components':<14} {'AIC':>10} {'BIC':>10}")
    for i, (a, b) in enumerate(zip(aic_scores, bic_scores)):
        marker = "  ← best" if i + 1 == best_n else ""
        print(f"  {i+1:<14} {a:>10.1f} {b:>10.1f}{marker}")
    print(f"\n  Best: {best_n} component(s)")
    for i in range(best_n):
        print(f"    Component {i+1}: μ={means[i]:.2f},  σ={stds[i]:.2f},  weight={weights[i]:.3f}")
    print()

    return best_gmm, bic_scores, aic_scores


dwell_gmm, dwell_bic, dwell_aic = fit_best_gmm(dwell_data, "Duration (ms)")
auc_gmm,   auc_bic,   auc_aic   = fit_best_gmm(auc_data,   "Area Above Baseline")


# ── Plotting ──────────────────────────────────
COMPONENT_COLORS = ["#e63946", "#2a9d8f", "#f4a261", "#6a4c93", "#ff6b6b"]

def plot_gmm(ax, data, gmm, title, color, x_label):
    ax.hist(data, bins=15, density=True, alpha=0.35, color=color,
            edgecolor="white", label="Data")

    x = np.linspace(data.min() * 0.85, data.max() * 1.1, 400)

    order = np.argsort(gmm.means_.flatten())
    for rank, i in enumerate(order):
        mean   = gmm.means_[i, 0]
        std    = np.sqrt(gmm.covariances_[i, 0, 0])
        weight = gmm.weights_[i]
        y_comp = weight * norm.pdf(x, mean, std)
        ax.fill_between(x, y_comp, alpha=0.2, color=COMPONENT_COLORS[rank])
        ax.plot(x, y_comp, color=COMPONENT_COLORS[rank], linewidth=1.8,
                label=f"Comp {rank+1}  μ={mean:.1f}, σ={std:.1f}, w={weight:.2f}")

    overall_pdf = np.exp(gmm.score_samples(x.reshape(-1, 1)))
    ax.plot(x, overall_pdf, "k-", linewidth=2.5, label="GMM (total)")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=8.5, framealpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_bic(ax, bic_scores, aic_scores, title):
    ns = range(1, len(bic_scores) + 1)
    ax.plot(ns, bic_scores, "o-", color="#e63946", linewidth=2, label="BIC")
    ax.plot(ns, aic_scores, "s--", color="#2a9d8f", linewidth=2, label="AIC")
    best_n = np.argmin(bic_scores) + 1
    ax.axvline(best_n, color="gray", linestyle=":", linewidth=1.5,
               label=f"Best n={best_n}")
    ax.set_title(f"{title} — BIC/AIC elbow", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Score")
    ax.set_xticks(list(ns))
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


fig = plt.figure(figsize=(16, 10), facecolor="#ffffff")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

plot_gmm(fig.add_subplot(gs[0, 0]), dwell_data, dwell_gmm,
         "Duration — GMM Fit", "#4c9be8", "Duration (ms)")
plot_bic(fig.add_subplot(gs[1, 0]), dwell_bic, dwell_aic, "Duration")

plot_gmm(fig.add_subplot(gs[0, 1]), auc_data, auc_gmm,
         "Area Above Baseline — GMM Fit", "#4caf74", "Area Above Baseline")
plot_bic(fig.add_subplot(gs[1, 1]), auc_bic, auc_aic, "Area Above Baseline")

fig.suptitle(f"GMM Fitting  —  {n_files} events", fontsize=15,
             fontweight="bold", y=1.01)

out_path = os.path.join(os.path.dirname(DATA_FOLDER), f"{DATA_FOLDER}_gmm_fit_results.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Plot saved → {out_path}")
