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
<<<<<<< HEAD
=======
HIST_BINS      = 17                   # shared bin count for all histograms
SCATTER_CLUSTER_MODE = "cross_pairs"         # "none" | "cross_pairs"
>>>>>>> main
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

<<<<<<< HEAD
def plot_gmm(ax, data, gmm, title, color, x_label):
    ax.hist(data, bins=15, density=True, alpha=0.35, color=color,
=======
def plot_gmm(ax, data, gmm, title, color, x_label, bins=HIST_BINS):
    ax.hist(data, bins=bins, density=True, alpha=0.35, color=color,
>>>>>>> main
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


<<<<<<< HEAD
=======
def plot_scatter_with_marginals(
    fig, duration_data, area_data, duration_gmm, area_gmm, bins=HIST_BINS
):
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[4.0, 1.2],
        height_ratios=[1.2, 4.0],
        hspace=0.05, wspace=0.05
    )

    ax_histx = fig.add_subplot(gs[0, 0])
    ax_joint = fig.add_subplot(gs[1, 0], sharex=ax_histx)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_joint)

    ax_joint.scatter(
        duration_data, area_data,
        s=50, alpha=0.65, c="#1f6aa5",
        edgecolors="white", linewidth=0.4
    )

    if SCATTER_CLUSTER_MODE == "cross_pairs":
        # Build cross-groups from rank-ordered 1D component assignments on each axis.
        duration_comp = duration_gmm.predict(duration_data.reshape(-1, 1))
        area_comp = area_gmm.predict(area_data.reshape(-1, 1))
        duration_rank_map = np.empty(duration_gmm.n_components, dtype=int)
        area_rank_map = np.empty(area_gmm.n_components, dtype=int)
        duration_rank_map[np.argsort(duration_gmm.means_.flatten())] = np.arange(duration_gmm.n_components)
        area_rank_map[np.argsort(area_gmm.means_.flatten())] = np.arange(area_gmm.n_components)
        duration_rank = duration_rank_map[duration_comp]
        area_rank = area_rank_map[area_comp]
        n_pairs = duration_gmm.n_components * area_gmm.n_components
        pair_cmap = plt.cm.get_cmap("Dark2", n_pairs)

        for i in range(duration_gmm.n_components):
            for j in range(area_gmm.n_components):
                mask = (duration_rank == i) & (area_rank == j)
                if not np.any(mask):
                    continue

                pair_idx = i * area_gmm.n_components + j
                color = pair_cmap(pair_idx)
                pts_x = duration_data[mask]
                pts_y = area_data[mask]
                ax_joint.scatter(
                    pts_x, pts_y,
                    s=46, c=[color], edgecolors="white", linewidth=0.4,
                    label=f"D{i + 1} × A{j + 1} (n={mask.sum()})", zorder=4
                )
    elif SCATTER_CLUSTER_MODE != "none":
        print(f"  NOTE: Unknown SCATTER_CLUSTER_MODE='{SCATTER_CLUSTER_MODE}', using 'none'.")

    ax_histx.hist(
        duration_data, bins=bins, density=True,
        color="#4c9be8", alpha=0.4, edgecolor="white"
    )
    ax_histy.hist(
        area_data, bins=bins, density=True, orientation="horizontal",
        color="#4caf74", alpha=0.4, edgecolor="white"
    )

    x = np.linspace(duration_data.min() * 0.85, duration_data.max() * 1.1, 400)
    order_x = np.argsort(duration_gmm.means_.flatten())
    for rank, i in enumerate(order_x):
        mean = duration_gmm.means_[i, 0]
        std = np.sqrt(duration_gmm.covariances_[i, 0, 0])
        weight = duration_gmm.weights_[i]
        y_comp = weight * norm.pdf(x, mean, std)
        ax_histx.plot(x, y_comp, color=COMPONENT_COLORS[rank], linewidth=1.6)
    ax_histx.plot(x, np.exp(duration_gmm.score_samples(x.reshape(-1, 1))), "k-", linewidth=2.1)

    y = np.linspace(area_data.min() * 0.85, area_data.max() * 1.1, 400)
    order_y = np.argsort(area_gmm.means_.flatten())
    for rank, i in enumerate(order_y):
        mean = area_gmm.means_[i, 0]
        std = np.sqrt(area_gmm.covariances_[i, 0, 0])
        weight = area_gmm.weights_[i]
        x_comp = weight * norm.pdf(y, mean, std)
        ax_histy.plot(x_comp, y, color=COMPONENT_COLORS[rank], linewidth=1.6)
    ax_histy.plot(np.exp(area_gmm.score_samples(y.reshape(-1, 1))), y, "k-", linewidth=2.1)

    ax_joint.set_xlabel("Duration (ms)", fontsize=11)
    ax_joint.set_ylabel("Area Above Baseline", fontsize=11)
    ax_joint.spines[["top", "right"]].set_visible(False)
    if SCATTER_CLUSTER_MODE == "cross_pairs":
        ax_joint.legend(fontsize=8, framealpha=0.75, loc="best")

    ax_histx.set_ylabel("Density")
    ax_histy.set_xlabel("Density")
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histy.tick_params(axis="y", labelleft=False)
    ax_histx.spines[["top", "right"]].set_visible(False)
    ax_histy.spines[["top", "right"]].set_visible(False)


>>>>>>> main
fig = plt.figure(figsize=(16, 10), facecolor="#ffffff")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

plot_gmm(fig.add_subplot(gs[0, 0]), dwell_data, dwell_gmm,
<<<<<<< HEAD
         "Duration — GMM Fit", "#4c9be8", "Duration (ms)")
plot_bic(fig.add_subplot(gs[1, 0]), dwell_bic, dwell_aic, "Duration")

plot_gmm(fig.add_subplot(gs[0, 1]), auc_data, auc_gmm,
         "Area Above Baseline — GMM Fit", "#4caf74", "Area Above Baseline")
=======
         "Duration — GMM Fit", "#4c9be8", "Duration (ms)", bins=HIST_BINS)
plot_bic(fig.add_subplot(gs[1, 0]), dwell_bic, dwell_aic, "Duration")

plot_gmm(fig.add_subplot(gs[0, 1]), auc_data, auc_gmm,
         "Area Above Baseline — GMM Fit", "#4caf74", "Area Above Baseline", bins=HIST_BINS)
>>>>>>> main
plot_bic(fig.add_subplot(gs[1, 1]), auc_bic, auc_aic, "Area Above Baseline")

fig.suptitle(f"GMM Fitting  —  {n_files} events", fontsize=15,
             fontweight="bold", y=1.01)

out_path = os.path.join(os.path.dirname(DATA_FOLDER), f"{DATA_FOLDER}_gmm_fit_results.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
<<<<<<< HEAD
plt.show()
print(f"Plot saved → {out_path}")
=======
print(f"Plot saved → {out_path}")

fig2 = plt.figure(figsize=(10, 9), facecolor="#ffffff")
plot_scatter_with_marginals(
    fig2, dwell_data, auc_data, dwell_gmm, auc_gmm, bins=HIST_BINS
)
fig2.suptitle(f"Data Distribution  —  {n_files} events", fontsize=14, fontweight="bold", y=0.98)

out_path_joint = os.path.join(
    os.path.dirname(DATA_FOLDER), f"{DATA_FOLDER}_scatter_with_marginals.png"
)
fig2.savefig(out_path_joint, dpi=150, bbox_inches="tight")
print(f"Plot saved → {out_path_joint}")

plt.show()
>>>>>>> main
