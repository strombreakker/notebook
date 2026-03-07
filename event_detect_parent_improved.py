#!/usr/bin/env python3
"""
Batch event extraction using the detection algorithm from TR_comparison.ipynb.

Reads CSV traces from an input folder and writes extracted event CSV files to an
output folder, preserving comment metadata lines that appear before the CSV header.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

METRIC_KEYS = {
    "Event Key",
    "Peak Time",
    "Peak Amplitude",
    "Duration",
    "Duration (samples)",
    "SNR",
    "FWHM",
    "Rise Time",
    "Decay Time",
    "Asymmetry",
    "Area Total",
    "Area Above Baseline",
    "Keep",
    "Event Start Index (global)",
    "Event End Index (global)",
    "Context Start Index (global)",
    "Context End Index (global)",
}

GENERATED_PREFIXES = (
    "Baseline corrected",
    "Event extracted",
    "Event source",
    "Event bounds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and extract one event from each CSV trace in a folder."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Parent folder containing CSV traces.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder for extracted event CSVs (default: <input-dir>_event_detected).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Include CSV files in nested subfolders.",
    )
    parser.add_argument(
        "--polarity",
        choices=("negative", "positive"),
        default="positive",
        help="Signal polarity used for event detection (default: positive).",
    )
    parser.add_argument(
        "--threshold-sigma",
        type=float,
        default=2.0,
        help="Detection threshold as sigma multiplier (default: 2.0).",
    )
    parser.add_argument(
        "--min-dwell-s",
        type=float,
        default=20e-6,
        help="Minimum dwell duration in seconds (default: 20e-6).",
    )
    parser.add_argument(
        "--merge-gap-s",
        type=float,
        default=10e-6,
        help="Merge event segments closer than this gap in seconds (default: 10e-6).",
    )
    parser.add_argument(
        "--als-lam",
        type=float,
        default=1e7,
        help="ALS lambda (default: 1e7).",
    )
    parser.add_argument(
        "--als-iter",
        type=int,
        default=20,
        help="ALS iterations (default: 20).",
    )
    parser.add_argument(
        "--refine-lam",
        type=float,
        default=5e7,
        help="Refined Whittaker lambda (default: 5e7).",
    )
    parser.add_argument(
        "--mask-k-sigma",
        type=float,
        default=3.0,
        help="Event mask threshold in sigma for baseline refinement (default: 3.0).",
    )
    parser.add_argument(
        "--mask-weight",
        type=float,
        default=1e-3,
        help="Weight applied to event points during baseline refinement (default: 1e-3).",
    )
    return parser.parse_args()


def find_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            txt = line.strip()
            if not txt or txt.startswith("#"):
                continue
            cols = [c.strip().lower() for c in txt.split(",")]
            if "time" in cols:
                return idx
    raise ValueError(f"Could not find data header line in: {path}")


def read_trace(path: Path) -> tuple[pd.DataFrame, int, list[str]]:
    header_row = find_header_row(path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    df = pd.read_csv(path, skiprows=header_row)
    return df, header_row, lines


def read_duration_ms(lines: list[str], header_row: int) -> float | None:
    for line in lines[:header_row]:
        if not line.startswith("#"):
            continue
        m = re.search(r"Duration:\s*([0-9.]+)\s*ms", line)
        if m:
            return float(m.group(1))
    return None


def parse_comment_metadata(lines: list[str], header_row: int) -> list[str]:
    return [line.rstrip("\n") for line in lines[:header_row] if line.startswith("#")]


def split_key_value(comment_line: str) -> tuple[str, str] | None:
    m = re.match(r"^#\s*([^:]+):\s*(.*)$", comment_line.strip())
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def keep_non_metric_comments(comment_lines: list[str]) -> list[str]:
    kept: list[str] = []
    for line in comment_lines:
        if line.strip() == "#":
            continue
        kv = split_key_value(line)
        if kv is None:
            kept.append(line)
            continue
        key, _ = kv
        if key in METRIC_KEYS:
            continue
        if any(key.startswith(prefix) for prefix in GENERATED_PREFIXES):
            continue
        kept.append(line)
    return kept


def infer_event_key(src_name: str, comment_lines: list[str]) -> str:
    for line in comment_lines:
        kv = split_key_value(line)
        if kv is None:
            continue
        key, val = kv
        if key == "Event Key" and val:
            return val
    m = re.search(r"(event_\d+)", src_name)
    if m:
        return m.group(1)
    return Path(src_name).stem


def infer_time_amplitude_columns(df: pd.DataFrame) -> tuple[str, str]:
    cols = list(df.columns)
    lowered = {c: str(c).strip().lower() for c in cols}

    time_col = None
    amp_col = None

    for c in cols:
        if lowered[c] == "time":
            time_col = c
            break
    if time_col is None:
        for c in cols:
            if "time" in lowered[c]:
                time_col = c
                break

    amp_keys = [
        "amplitude",
        "current",
        "ipore",
        "pore_current",
        "amp",
        "i",
    ]
    for key in amp_keys:
        for c in cols:
            if lowered[c] == key:
                amp_col = c
                break
        if amp_col is not None:
            break
    if amp_col is None:
        for key in amp_keys:
            for c in cols:
                if len(key) > 2 and key in lowered[c]:
                    amp_col = c
                    break
            if amp_col is not None:
                break

    if time_col is None or amp_col is None:
        raise ValueError(f"Couldn't infer time/amplitude columns. Columns: {cols}")

    return time_col, amp_col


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
    length = len(y)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), format="csc")
    w = np.ones(length)

    for _ in range(niter):
        w_mat = sparse.spdiags(w, 0, length, length)
        z_mat = (w_mat + lam * (d2.T @ d2)).tocsc()
        z = spsolve(z_mat, w * y)
        w = p * (y > z) + (1 - p) * (y < z)

    return z


def whittaker_smooth(y: np.ndarray, lam: float, w: np.ndarray) -> np.ndarray:
    length = len(y)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), format="csc")
    w_mat = sparse.spdiags(w, 0, length, length)
    z_mat = (w_mat + lam * (d2.T @ d2)).tocsc()
    return spsolve(z_mat, w * y)


def improved_baseline(
    signal: np.ndarray,
    polarity: str,
    als_lam: float,
    als_iter: int,
    refine_lam: float,
    mask_k_sigma: float,
    mask_weight: float,
) -> np.ndarray:
    p = 0.001 if polarity == "positive" else 0.999
    b1 = baseline_als(signal, lam=als_lam, p=p, niter=als_iter)

    residual1 = signal - b1
    sigma1 = robust_sigma(residual1)

    if polarity == "positive":
        event_mask = residual1 > mask_k_sigma * sigma1
    else:
        event_mask = residual1 < -mask_k_sigma * sigma1

    w = np.ones_like(signal)
    w[event_mask] = mask_weight
    b2 = whittaker_smooth(signal, lam=refine_lam, w=w)

    residual2 = signal - b2
    if np.any(~event_mask):
        b2 = b2 + np.median(residual2[~event_mask])
    else:
        b2 = b2 + np.median(residual2)

    return signal - b2


def infer_time_scale_to_ms(
    df: pd.DataFrame,
    time_col: str,
    event_rows: pd.DataFrame | None,
    duration_ms: float | None,
) -> float:
    span_raw = float(df[time_col].max()) - float(df[time_col].min())

    if duration_ms is not None and span_raw > 0:
        ratio_full = duration_ms / span_raw
        if 500.0 <= ratio_full <= 2000.0:
            return 1000.0
        if 0.5 <= ratio_full <= 2.0:
            return 1.0

    if duration_ms is not None and event_rows is not None and not event_rows.empty:
        event_width_raw = float(event_rows[time_col].max()) - float(event_rows[time_col].min())
        if event_width_raw > 0:
            ratio = duration_ms / event_width_raw
            if 500.0 <= ratio <= 2000.0:
                return 1000.0
            if 0.5 <= ratio <= 2.0:
                return 1.0

    if span_raw < 1.0:
        return 1000.0
    return 1.0


def detect_event_bounds(
    df: pd.DataFrame,
    time_col: str,
    amp_col: str,
    args: argparse.Namespace,
) -> tuple[float, float, float, float, float, float] | None:
    t = df[time_col].to_numpy(float)
    i = df[amp_col].to_numpy(float)

    order = np.argsort(t)
    t = t[order]
    i = i[order]

    if len(t) < 3:
        return None

    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return None

    fs = 1.0 / dt
    y = improved_baseline(
        signal=i,
        polarity=args.polarity,
        als_lam=args.als_lam,
        als_iter=args.als_iter,
        refine_lam=args.refine_lam,
        mask_k_sigma=args.mask_k_sigma,
        mask_weight=args.mask_weight,
    )

    sigma = robust_sigma(y)
    thr = args.threshold_sigma * sigma

    if args.polarity == "negative":
        mask = y < -thr
    else:
        mask = y > thr

    events = contiguous_regions(mask)
    events = merge_close(events, int(round(args.merge_gap_s * fs)))

    filtered: list[tuple[int, int]] = []
    for s, e in events:
        dwell = (t[e] - t[s]) + dt
        if dwell >= args.min_dwell_s:
            filtered.append((s, e))

    if not filtered:
        return None

    def segment_strength(seg: tuple[int, int]) -> float:
        s, e = seg
        seg_y = y[s : e + 1]
        return -np.min(seg_y) if args.polarity == "negative" else np.max(seg_y)

    s, e = max(filtered, key=segment_strength)
    t0_raw = float(t[s])
    t1_raw = float(t[e])
    dwell_raw = ((t1_raw - t0_raw) + dt)
    return t0_raw, t1_raw, dt, dwell_raw, sigma, thr


def select_region_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "region" not in df.columns:
        return df.iloc[0:0].copy()
    region_norm = df["region"].astype(str).str.strip().str.lower()
    return df[region_norm == "event"].copy()


def compute_event_metrics(
    event_df: pd.DataFrame,
    time_col: str,
    amp_col: str,
    scale_to_ms: float,
    polarity: str,
) -> dict[str, float | int | bool]:
    work = event_df[[time_col, amp_col]].copy()
    work[time_col] = work[time_col].astype(float)
    work[amp_col] = work[amp_col].astype(float)
    work = work.sort_values(time_col).reset_index(drop=True)

    t = work[time_col].to_numpy(float)
    a = work[amp_col].to_numpy(float)
    n = len(work)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty event data.")

    if n > 1:
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.0
    else:
        dt = 0.0

    t_ms = t * scale_to_ms
    duration_ms = ((t[-1] - t[0]) + dt) * scale_to_ms if n > 1 else 0.0

    z = a if polarity == "positive" else -a
    peak_idx = int(np.argmax(z))
    peak_time_s = float(t[peak_idx])
    peak_amp_nA = float(a[peak_idx])
    peak_z = float(z[peak_idx])

    sigma = robust_sigma(a)
    snr = (peak_z / sigma) if sigma > 0 and np.isfinite(sigma) else 0.0

    half = 0.5 * peak_z
    ids_fwhm = np.flatnonzero(z >= half)
    if ids_fwhm.size > 0:
        fwhm_ms = ((t[ids_fwhm[-1]] - t[ids_fwhm[0]]) + dt) * scale_to_ms
    else:
        fwhm_ms = 0.0

    lo = 0.1 * peak_z
    hi = 0.9 * peak_z
    pre_idx = np.arange(0, peak_idx + 1)
    post_idx = np.arange(peak_idx, n)

    pre10 = pre_idx[z[pre_idx] >= lo]
    pre90 = pre_idx[z[pre_idx] >= hi]
    if pre10.size and pre90.size:
        rise_ms = (t[pre90[0]] - t[pre10[0]]) * scale_to_ms
    else:
        rise_ms = 0.0

    post90 = post_idx[z[post_idx] <= hi]
    post10 = post_idx[z[post_idx] <= lo]
    if post90.size and post10.size:
        decay_ms = (t[post10[0]] - t[post90[0]]) * scale_to_ms
    else:
        decay_ms = 0.0

    asymmetry = (rise_ms / decay_ms) if decay_ms > 0 else 0.0

    area_total = float(np.trapezoid(a, t_ms)) if n > 1 else 0.0
    area_above = float(np.trapezoid(np.clip(z, 0.0, None), t_ms)) if n > 1 else 0.0

    return {
        "Peak Time": peak_time_s,
        "Peak Amplitude": peak_amp_nA,
        "Duration": duration_ms,
        "Duration (samples)": int(n),
        "SNR": snr,
        "FWHM": fwhm_ms,
        "Rise Time": rise_ms,
        "Decay Time": decay_ms,
        "Asymmetry": asymmetry,
        "Area Total": area_total,
        "Area Above Baseline": area_above,
        "Keep": True,
    }


def write_detected(
    out_path: Path,
    original_lines: list[str],
    header_row: int,
    detected_df: pd.DataFrame,
    src_name: str,
    event_key: str,
    preserved_comments: list[str],
    metrics: dict[str, float | int | bool],
    source: str,
    event_start_ms: float | None,
    event_end_ms: float | None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fout:
        if preserved_comments:
            for line in preserved_comments:
                fout.write(f"{line}\n")
            fout.write("#\n")
        fout.write(f"# Event Key: {event_key}\n")
        fout.write(f"# Peak Time: {float(metrics['Peak Time']):.6f} s\n")
        fout.write(f"# Peak Amplitude: {float(metrics['Peak Amplitude']):.6f} nA\n")
        fout.write(f"# Duration: {float(metrics['Duration']):.4f} ms\n")
        fout.write(f"# Duration (samples): {int(metrics['Duration (samples)'])}\n")
        fout.write(f"# SNR: {float(metrics['SNR']):.4f}\n")
        fout.write(f"# FWHM: {float(metrics['FWHM']):.4f} ms\n")
        fout.write(f"# Rise Time: {float(metrics['Rise Time']):.4f} ms\n")
        fout.write(f"# Decay Time: {float(metrics['Decay Time']):.4f} ms\n")
        fout.write(f"# Asymmetry: {float(metrics['Asymmetry']):.4f}\n")
        fout.write(f"# Area Total: {float(metrics['Area Total']):.6f}\n")
        fout.write(f"# Area Above Baseline: {float(metrics['Area Above Baseline']):.6f}\n")
        fout.write(f"# Keep: {bool(metrics['Keep'])}\n")
        fout.write("#\n")
        fout.write(f"# Event extracted from {src_name}\n")
        fout.write(f"# Event source: {source}\n")
        if event_start_ms is not None and event_end_ms is not None:
            fout.write(
                "# Event bounds (ms): "
                f"start={event_start_ms:.6f}, end={event_end_ms:.6f}, "
                f"dwell={float(metrics['Duration']):.6f}\n"
            )
        fout.write("#\n")
        detected_df.to_csv(fout, index=False, float_format="%.10f")


def process_one(path: Path, out_path: Path, args: argparse.Namespace) -> None:
    df, header_row, lines = read_trace(path)
    comment_lines = parse_comment_metadata(lines, header_row)
    preserved_comments = keep_non_metric_comments(comment_lines)
    event_key = infer_event_key(path.name, comment_lines)

    time_col, amp_col = infer_time_amplitude_columns(df)
    duration_ms_meta = read_duration_ms(lines, header_row)
    region_rows = select_region_rows(df)

    scale_to_ms = infer_time_scale_to_ms(
        df=df,
        time_col=time_col,
        event_rows=region_rows if not region_rows.empty else None,
        duration_ms=duration_ms_meta,
    )

    detected = detect_event_bounds(df=df, time_col=time_col, amp_col=amp_col, args=args)

    source = "none"
    event_start_ms = None
    event_end_ms = None

    if detected is not None:
        t0_raw, t1_raw, _, dwell_raw, _, _ = detected
        event_start_ms = t0_raw * scale_to_ms
        event_end_ms = t1_raw * scale_to_ms
        source = "detected"
        out_df = df[(df[time_col].to_numpy(float) >= t0_raw) & (df[time_col].to_numpy(float) <= t1_raw)].copy()
        if out_df.empty:
            out_df = df.copy()
            source = "detected_fallback_full"
    elif not region_rows.empty:
        out_df = region_rows.copy()
        source = "region"
        event_start_ms = float(region_rows[time_col].min()) * scale_to_ms
        event_end_ms = float(region_rows[time_col].max()) * scale_to_ms
    else:
        out_df = df.copy()
        source = "full_trace"

    metrics = compute_event_metrics(
        event_df=out_df,
        time_col=time_col,
        amp_col=amp_col,
        scale_to_ms=scale_to_ms,
        polarity=args.polarity,
    )
    if duration_ms_meta is not None and (detected is None and not region_rows.empty):
        metrics["Duration"] = float(duration_ms_meta)

    write_detected(
        out_path=out_path,
        original_lines=lines,
        header_row=header_row,
        detected_df=out_df,
        src_name=path.name,
        event_key=event_key,
        preserved_comments=preserved_comments,
        metrics=metrics,
        source=source,
        event_start_ms=event_start_ms,
        event_end_ms=event_end_ms,
    )


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input folder does not exist or is not a directory: {input_dir}")

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else input_dir.with_name(f"{input_dir.name}_event_detected")
    )
    pattern = "**/*.csv" if args.recursive else "*.csv"
    csv_files = sorted(input_dir.glob(pattern))

    if not csv_files:
        print(f"No CSV files found in {input_dir} (recursive={args.recursive}).")
        return

    print(f"Input folder : {input_dir}")
    print(f"Output folder: {output_dir}")
    print(f"CSV files    : {len(csv_files)}")

    ok = 0
    failed = 0

    for idx, path in enumerate(csv_files, start=1):
        rel = path.relative_to(input_dir)
        out_path = output_dir / rel
        try:
            process_one(path, out_path, args)
            ok += 1
            if idx % 25 == 0 or idx == len(csv_files):
                print(f"Processed {idx}/{len(csv_files)}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERROR] {path}: {exc}")

    print(f"Done. written={ok}, failed={failed}")


if __name__ == "__main__":
    main()
