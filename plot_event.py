#!/usr/bin/env python3
"""Simple CSV plotting helper.
Reads a CSV with optional comment lines starting with '#'. Expects columns 'time' and 'amplitude'.
Saves a PNG next to the CSV file.

Usage: python3 plot_event.py /path/to/file.csv
"""
import sys
from pathlib import Path

def read_csv_fallback(path):
    # robust fallback using csv if pandas/numpy missing
    import csv
    times = []
    amps = []
    with open(path, 'r', newline='') as f:
        reader = csv.reader(line for line in f if not line.lstrip().startswith('#'))
        header = next(reader, None)
        if header is None:
            raise ValueError('Empty or comment-only file')
        # find index for time/amplitude
        try:
            ti = header.index('time')
            ai = header.index('amplitude')
        except ValueError:
            # assume first two columns
            ti, ai = 0, 1
        for row in reader:
            if len(row) < max(ti, ai) + 1:
                continue
            times.append(float(row[ti]))
            amps.append(float(row[ai]))
    return times, amps


def load_data(path):
    # Try pandas, then numpy, then fallback to csv
    try:
        import pandas as pd
        df = pd.read_csv(path, comment='#')
        if 'time' in df.columns and 'amplitude' in df.columns:
            return df['time'].values, df['amplitude'].values
        # fallback: take first two columns
        cols = df.columns
        return df[cols[0]].values, df[cols[1]].values
    except Exception:
        pass
    try:
        import numpy as np
        data = np.genfromtxt(path, delimiter=',', comments='#', names=True)
        # genfromtxt with names=True creates a structured array
        if data.dtype.names is not None:
            names = data.dtype.names
            # prefer 'time' and 'amplitude'
            if 'time' in names and 'amplitude' in names:
                return data['time'], data['amplitude']
            else:
                return data[names[0]], data[names[1]]
        else:
            # plain 2-column data
            return data[:,0], data[:,1]
    except Exception:
        pass
    # final fallback
    return read_csv_fallback(path)


def main():
    if len(sys.argv) < 2:
        print('Usage: plot_event.py /path/to/file.csv')
        sys.exit(1)
    p = Path(sys.argv[1])
    if not p.exists():
        print(f'File not found: {p}')
        sys.exit(2)
    try:
        times, amps = load_data(p)
    except Exception as e:
        print('Failed to load data:', e)
        sys.exit(3)

    # lazy import of matplotlib (user may need to install)
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print('matplotlib is not available:', e)
        print('Install it with: python3 -m pip install --user matplotlib')
        sys.exit(4)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, amps, lw=0.6)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('amplitude (nA)')
    ax.set_title(p.stem)
    ax.grid(True, alpha=0.3)

    out = p.with_suffix('.png')
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print('Saved plot to', out)

if __name__ == '__main__':
    main()
