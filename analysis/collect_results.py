"""Collect the per-run JSON files of an experiment into one CSV, with EER columns converted to %.

Example:
  python analysis/collect_results.py "runs/whugait_*.json" results/whugait_main_10seeds.csv
"""
import glob
import json
import sys

import pandas as pd


def main():
    pattern, out = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    df = pd.DataFrame([json.load(open(f)) for f in files])
    eer = [c for c in df.columns if "eer" in c]
    df[eer] = df[eer] * 100
    df = df.sort_values([c for c in ("dataset", "sampler", "window", "arch", "seed") if c in df.columns])
    df.to_csv(out, index=False)
    print(f"{len(df)} runs -> {out}")


if __name__ == "__main__":
    main()
