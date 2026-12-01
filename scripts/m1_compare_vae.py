"""Stimulus-grouped paired Val MSE intervals for final M1.2 VAE selection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.new.open(newline="") as handle:
        new_rows = list(csv.DictReader(handle))
    with args.old.open(newline="") as handle:
        old_rows = list(csv.DictReader(handle))
    new = {int(row["image_index"]): row for row in new_rows}
    if len(new) != 2481:
        raise ValueError("expected 2481 unique E04 Val stimuli")
    rng = np.random.default_rng(args.seed)
    output = []
    for group in ("V0", "V1", "Linear_refit"):
        old = {int(row["image_index"]): row for row in old_rows if row["group"] == group}
        if set(old) != set(new):
            raise ValueError(f"Val stimulus mismatch for {group}")
        ids = sorted(new)
        for view in ("single_trial_mse", "stimulus_mean_mse"):
            delta = np.asarray([float(old[i][view]) - float(new[i][view]) for i in ids])
            indices = rng.integers(0, len(ids), size=(2000, len(ids)))
            lower, upper = np.quantile(delta[indices].mean(1), [0.025, 0.975])
            output.append({"reference": group, "view": view,
                           "reference_minus_new_mse_mean": float(delta.mean()),
                           "ci95_low": float(lower), "ci95_high": float(upper),
                           "stimuli": len(ids)})
    args.output.write_text(json.dumps({"split": "E04 Val", "seed": args.seed,
        "interval_method": "paired stimulus bootstrap, 2000 resamples",
        "comparisons": output, "holdout_accessed": False}, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
