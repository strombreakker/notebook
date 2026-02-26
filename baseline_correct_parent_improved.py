#!/usr/bin/env python3
"""
Batch baseline correction using the improved method from
'csv_event baseline correction_dwell time_AUC calculation_Improved 1.ipynb'.

Reads CSV traces from a parent folder and writes corrected CSV files to
an output folder, preserving metadata lines that appear before the CSV header.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline-correct all CSV files in a folder (optionally recursive)."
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
        help="Output folder for corrected CSVs (default: <input-dir>_baseline_corrected).",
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
        help="Signal polarity used by improved baseline correction (default: positive).",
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
        help="Event mask threshold in sigma (default: 3.0).",
    )
    parser.add_argument(
        "--mask-weight",
        type=float,
        default=1e-3,
        help="Weight applied to detected event points (default: 1e-3).",
    )
    return parser.parse_args()


def infer_time_current_columns(df: pd.DataFrame) -> tuple[str, str]:
    cols = list(df.columns)
    lowered = {c: str(c).lower() for c in cols}
    time_keys = ["time", "t", "seconds", "sec", "timestamp"]
    curr_keys = [
        "current",
        "ipore",
        "i",
        "pore_current",
        "amp",
        "amplitude",
        "pa",
        "na",
        "ua",
    ]

    def pick_column(keys: list[str]) -> str | None:
        for k in keys:
            for c in cols:
                if lowered[c] == k:
                    return c
        for k in keys:
            if len(k) < 3:
                continue
            for c in cols:
                if k in lowered[c]:
                    return c
        return None

    time_col = pick_column(time_keys)
    curr_col = pick_column(curr_keys)

    if time_col is None or curr_col is None:
        raise ValueError(f"Couldn't infer time/current columns. Columns: {cols}")

    return time_col, curr_col


def robust_sigma(x: np.ndarray) -> float:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad if mad > 0 else float(np.std(x))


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
) -> tuple[np.ndarray, np.ndarray]:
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

    corrected = signal - b2
    return b2, corrected


def find_header_row(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            txt = line.strip().lower()
            if not txt or txt.startswith("#"):
                continue
            if txt.startswith("time,"):
                return idx
    raise ValueError(f"Could not find data header line in: {path}")


def read_trace(path: Path) -> tuple[pd.DataFrame, int, list[str]]:
    header_row = find_header_row(path)
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    df = pd.read_csv(path, skiprows=header_row)
    return df, header_row, lines


def write_corrected(
    out_path: Path,
    original_lines: list[str],
    header_row: int,
    corrected_df: pd.DataFrame,
    src_name: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fout:
        if header_row > 0:
            fout.writelines(original_lines[:header_row])
            if not original_lines[header_row - 1].rstrip().endswith("#"):
                fout.write("#\n")
        fout.write(f"# Baseline corrected (improved) from {src_name}\n")
        fout.write("#\n")
        corrected_df.to_csv(fout, index=False, float_format="%.10f")


def process_one(path: Path, out_path: Path, args: argparse.Namespace) -> None:
    df, header_row, lines = read_trace(path)
    time_col, curr_col = infer_time_current_columns(df)

    t = df[time_col].to_numpy(float)
    i = df[curr_col].to_numpy(float)

    order = np.argsort(t)
    t = t[order]
    i = i[order]

    _, y = improved_baseline(
        signal=i,
        polarity=args.polarity,
        als_lam=args.als_lam,
        als_iter=args.als_iter,
        refine_lam=args.refine_lam,
        mask_k_sigma=args.mask_k_sigma,
        mask_weight=args.mask_weight,
    )

    corrected_df = pd.DataFrame({time_col: t, curr_col: y})

    write_corrected(
        out_path=out_path,
        original_lines=lines,
        header_row=header_row,
        corrected_df=corrected_df,
        src_name=path.name,
    )


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input folder does not exist or is not a directory: {input_dir}")

    output_dir = args.output_dir.resolve() if args.output_dir else input_dir.with_name(f"{input_dir.name}_baseline_corrected")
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
