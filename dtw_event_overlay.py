from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve


# Event-detection settings (mirrors TR_comparison.ipynb defaults)
POLARITY = "positive"  # "negative" for dips
THRESHOLD_SIGMA = 2.0
MIN_DWELL_S = 20e-6
MERGE_GAP_S = 10e-6

ALS_LAM = 1e7
ALS_ITER = 20
REFINE_LAM = 5e7
MASK_K_SIGMA = 3.0
MASK_WEIGHT = 1e-3


def read_duration_ms(csv_path: Path) -> float | None:
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if line.startswith("# Duration:"):
                m = re.search(r"Duration:\s*([0-9.]+)\s*ms", line)
                if m:
                    return float(m.group(1))
    return None


def robust_sigma(x: np.ndarray) -> float:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad if mad > 0 else float(np.std(x))


def contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def merge_close(events: list[tuple[int, int]], max_gap_samples: int) -> list[tuple[int, int]]:
    if not events:
        return []
    events = sorted(events, key=lambda x: x[0])
    merged = [events[0]]
    for s, e in events[1:]:
        ps, pe = merged[-1]
        if s - pe - 1 <= max_gap_samples:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def baseline_als(y: np.ndarray, lam: float, p: float, niter: int = 20) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(L - 2, L), format="csc")
    w = np.ones(L, dtype=float)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L, format="csc")
        Z = W + lam * (D.T @ D)
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def whittaker_smooth(y: np.ndarray, lam: float, w: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(L - 2, L), format="csc")
    W = sparse.spdiags(w, 0, L, L, format="csc")
    Z = W + lam * (D.T @ D)
    return spsolve(Z, w * y)


def improved_baseline(i: np.ndarray, polarity: str) -> np.ndarray:
    p = 0.001 if polarity == "positive" else 0.999
    b1 = baseline_als(i, lam=ALS_LAM, p=p, niter=ALS_ITER)

    r1 = i - b1
    sig1 = robust_sigma(r1)
    if polarity == "positive":
        event_mask = r1 > MASK_K_SIGMA * sig1
    else:
        event_mask = r1 < -MASK_K_SIGMA * sig1

    w = np.ones_like(i)
    w[event_mask] = MASK_WEIGHT
    b2 = whittaker_smooth(i, lam=REFINE_LAM, w=w)

    r2 = i - b2
    if np.any(~event_mask):
        b2 = b2 + np.median(r2[~event_mask])
    else:
        b2 = b2 + np.median(r2)

    return i - b2


def infer_time_scale_to_ms(df: pd.DataFrame, event_rows: pd.DataFrame | None, duration_ms: float | None) -> float:
    if duration_ms is not None and event_rows is not None and not event_rows.empty:
        event_width_raw = float(event_rows["time"].max()) - float(event_rows["time"].min())
        if event_width_raw > 0:
            ratio = duration_ms / event_width_raw
            if 500.0 <= ratio <= 2000.0:
                return 1000.0
            if 0.5 <= ratio <= 2.0:
                return 1.0

    span_raw = float(df["time"].max()) - float(df["time"].min())
    if span_raw < 1.0:
        return 1000.0
    return 1.0


def detect_event_bounds(df: pd.DataFrame, time_scale_to_ms: float) -> tuple[float, float] | None:
    t = df["time"].to_numpy(float)
    i = df["amplitude"].to_numpy(float)

    order = np.argsort(t)
    t = t[order]
    i = i[order]

    if len(t) < 3:
        return None

    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return None

    fs = 1.0 / dt
    y = improved_baseline(i, polarity=POLARITY)

    sigma = robust_sigma(y)
    thr = THRESHOLD_SIGMA * sigma
    if POLARITY == "negative":
        mask = y < -thr
    else:
        mask = y > thr

    events = contiguous_regions(mask)
    events = merge_close(events, int(round(MERGE_GAP_S * fs)))

    filtered: list[tuple[int, int]] = []
    for s, e in events:
        dwell = (t[e] - t[s]) + dt
        if dwell >= MIN_DWELL_S:
            filtered.append((s, e))

    if not filtered:
        return None

    def segment_strength(seg: tuple[int, int]) -> float:
        s, e = seg
        seg_y = y[s : e + 1]
        return -np.min(seg_y) if POLARITY == "negative" else np.max(seg_y)

    s, e = max(filtered, key=segment_strength)
    return float(t[s] * time_scale_to_ms), float(t[e] * time_scale_to_ms)


def load_event_trace(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, comment="#")
    required = {"time", "amplitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    has_region = "region" in df.columns
    duration_ms = read_duration_ms(csv_path)
    event_rows = df[df["region"].astype(str).str.strip().str.lower() == "event"] if has_region else None

    scale = infer_time_scale_to_ms(df, event_rows, duration_ms)
    df = df.copy()
    df["time_ms"] = df["time"].astype(float) * scale
    df["amplitude"] = df["amplitude"].astype(float)

    if event_rows is not None and not event_rows.empty:
        region_norm = df["region"].astype(str).str.strip().str.lower()
        keep_regions = {"context_before", "event", "context_after"}
        out = df[region_norm.isin(keep_regions)].copy()
        if out.empty:
            out = df[region_norm == "event"].copy()
    else:
        bounds = detect_event_bounds(df, time_scale_to_ms=scale)
        if bounds is None:
            out = df.copy()
        else:
            t0, t1 = bounds
            out = df[(df["time_ms"] >= t0) & (df["time_ms"] <= t1)].copy()
            if out.empty:
                out = df.copy()

    out = out.sort_values("time_ms").reset_index(drop=True)
    out["time_ms"] = out["time_ms"] - float(out["time_ms"].min())
    return out[["time_ms", "amplitude"]]


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = float(np.mean(x))
    sig = float(np.std(x))
    if sig == 0:
        return x - mu
    return (x - mu) / sig


def dtw_path(x: np.ndarray, y: np.ndarray) -> list[tuple[int, int]]:
    n = len(x)
    m = len(y)
    cost = np.full((n + 1, m + 1), np.inf, dtype=float)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            d = abs(xi - y[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    i, j = n, m
    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = [cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]]
        step = int(np.argmin(steps))
        if step == 0:
            i -= 1
        elif step == 1:
            j -= 1
        else:
            i -= 1
            j -= 1

    while i > 0:
        i -= 1
        path.append((i, 0))
    while j > 0:
        j -= 1
        path.append((0, j))

    path.reverse()
    return path


def warp_to_reference(values: np.ndarray, ref_values_for_dtw: np.ndarray, values_for_dtw: np.ndarray) -> np.ndarray:
    path = dtw_path(values_for_dtw, ref_values_for_dtw)
    m = len(ref_values_for_dtw)

    buckets: list[list[float]] = [[] for _ in range(m)]
    for i, j in path:
        buckets[j].append(float(values[i]))

    warped = np.full(m, np.nan, dtype=float)
    for j, b in enumerate(buckets):
        if b:
            warped[j] = float(np.mean(b))

    valid = np.flatnonzero(np.isfinite(warped))
    if valid.size == 0:
        raise ValueError("DTW produced no valid mapping.")
    if valid.size < m:
        missing = np.flatnonzero(~np.isfinite(warped))
        warped[missing] = np.interp(missing, valid, warped[valid])

    return warped


def align_folder_events(
    folder: Path, max_files: int | None = None
) -> tuple[np.ndarray, np.ndarray, list[Path], np.ndarray]:
    csv_paths = sorted(folder.glob("*.csv"))
    if max_files is not None:
        csv_paths = csv_paths[:max_files]

    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    traces = [load_event_trace(p) for p in csv_paths]

    traces = [t for t in traces if len(t) >= 8]
    if not traces:
        raise ValueError("No valid event traces after filtering.")

    lengths = np.array([len(t) for t in traces])
    ref_idx = int(np.argmin(np.abs(lengths - np.median(lengths))))

    ref_amp = traces[ref_idx]["amplitude"].to_numpy(float)
    ref_t = traces[ref_idx]["time_ms"].to_numpy(float)
    ref_z = zscore(ref_amp)

    aligned = []
    kept_paths = []
    for p, t in zip(csv_paths, traces):
        amp = t["amplitude"].to_numpy(float)
        amp_z = zscore(amp)
        warped = warp_to_reference(amp, ref_values_for_dtw=ref_z, values_for_dtw=amp_z)
        aligned.append(warped)
        kept_paths.append(p)

    aligned_arr = np.vstack(aligned)
    median_trace = np.median(aligned_arr, axis=0)

    ref_time = ref_t - ref_t[0]
    return ref_time, aligned_arr, kept_paths, median_trace


def plot_aligned_traces(
    ref_time: np.ndarray, aligned: np.ndarray, median_trace: np.ndarray, title: str
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))

<<<<<<< HEAD
    for row in aligned:
        ax.plot(ref_time, row, color="#1f77b4", alpha=0.25, linewidth=1.0)
=======
    for idx, row in enumerate(aligned):
        label = "Individual events" if idx == 0 else None
        ax.plot(ref_time, row, color="#1f77b4", alpha=0.25, linewidth=1.0, label=label)
>>>>>>> main

    ax.plot(ref_time, median_trace, color="black", linewidth=2.6, label="Median")

    ax.set_xlabel("Aligned event time (ms)")
    ax.set_ylabel("Current (nA)")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="DTW-align nanopore event CSV traces from one folder.")
    parser.add_argument("folder", type=Path, help="Folder containing event CSV files")
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap on number of CSV files")
    parser.add_argument("--output", type=Path, default=None, help="Optional output image path (e.g. aligned.png)")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window")
    args = parser.parse_args()

    ref_time, aligned, kept_paths, median_trace = align_folder_events(args.folder, max_files=args.max_files)

    print(f"Loaded and aligned {aligned.shape[0]} traces from: {args.folder}")
    print(f"Reference length: {aligned.shape[1]} samples")
    print(f"Example files: {kept_paths[0].name} ... {kept_paths[-1].name}")

    fig = plot_aligned_traces(ref_time, aligned, median_trace, title=f"DTW-aligned events ({args.folder.name})")
    if args.output is not None:
        fig.savefig(args.output, dpi=300)
        print(f"Saved figure: {args.output}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
