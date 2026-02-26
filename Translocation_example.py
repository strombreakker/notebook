from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# This example shows how to visualize a single translocation event trace with a shaded area indicating the detected event region.
# Detects one big event in the trace.
# Used this to show how a translocation looks like.


# Single input sample
csv_path = Path(
    "10nmAu_500mV_traces_baseline_corrected/"
    "10nmAu_500mV_event_event_00001_2026-02-11T12-12-38.csv"
)

if not csv_path.exists():
    raise FileNotFoundError(f"CSV file not found: {csv_path}")


df = pd.read_csv(csv_path, comment="#")
required = {"time", "amplitude"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

# Simple time normalization: use ms on x-axis.
time_scale_to_ms = 1000.0 if (df["time"].max() - df["time"].min()) < 1.0 else 1.0
x_ms = df["time"] * time_scale_to_ms
y_na = df["amplitude"]


def find_big_event_mask(y: np.ndarray, k_sigma: float = 4.0) -> np.ndarray:
    # Robust noise estimate (MAD-based)
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)))
    sigma = 1.4826 * mad if mad > 0 else float(np.std(y))
    if not np.isfinite(sigma) or sigma <= 0:
        return np.zeros_like(y, dtype=bool)

    threshold = med + k_sigma * sigma
    above = y > threshold
    idx = np.flatnonzero(above)
    if idx.size == 0:
        return np.zeros_like(y, dtype=bool)

    # Contiguous regions above threshold
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]

    # Keep the strongest region (highest peak)
    best_s, best_e = starts[0], ends[0]
    best_peak = float(np.max(y[best_s:best_e + 1]))
    for s, e in zip(starts[1:], ends[1:]):
        peak = float(np.max(y[s:e + 1]))
        if peak > best_peak:
            best_peak = peak
            best_s, best_e = s, e

    mask = np.zeros_like(y, dtype=bool)
    mask[best_s:best_e + 1] = True
    return mask

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(x_ms, y_na, color="#1f4de3", lw=1.8)

# Shade area above baseline (60% opacity).
baseline_level = 0.0
event_mask = find_big_event_mask(y_na.to_numpy(float))
ax.fill_between(
    x_ms,
    baseline_level,
    y_na,
    where=(event_mask & (y_na > baseline_level)),
    color="#edae31",
    alpha=0.6,
)

# Keep only axis labels, hide axis values/ticks.
ax.set_xlabel("Time (ms)", fontsize=14)
ax.set_ylabel("Current (nA)", fontsize=14)
ax.set_xticks([])
ax.set_yticks([])

for spine in ax.spines.values():
    spine.set_color("#333333")
    spine.set_linewidth(1.1)

fig.tight_layout()
plt.show()
