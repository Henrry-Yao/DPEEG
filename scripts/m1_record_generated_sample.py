"""Record one trained image-only generation smoke without loading EEG targets."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.m1_visualize import plot_full_channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--mapper-checkpoint", type=Path, required=True)
    args = ap.parse_args()
    out = args.sample.resolve().parent
    if any((out / name).exists() for name in ("results.csv", "summary.json", "config.json", "run_info.json")):
        raise FileExistsError("existing run record")
    (out / "logs").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    with np.load(args.sample, allow_pickle=False) as data:
        eeg = data["eeg"].copy()
        channels = data["channel_names"].copy()
        times = data["times_seconds"].copy()
        images = data["image_paths"].copy()
        unit, mode = str(data["unit"]), str(data["mode"])
    if eeg.shape != (1, 63, 250) or channels.shape != (63,) or times.shape != (250,):
        raise ValueError("invalid saved image-to-EEG tensor")
    if not np.isfinite(eeg).all() or unit != "whitened_unitless" or mode != "deterministic":
        raise ValueError("invalid saved EEG values or representation")
    figure = plot_full_channels(eeg[0], channels, times, out / "figures/63_channels.png",
                                title="Trained mapper: one Train image (whitened units)")
    record = {"status": "trained_mapper_image_only_smoke", "n_images": 1,
              "output_shape": list(eeg.shape), "finite": True,
              "minimum": float(eeg.min()), "maximum": float(eeg.max()),
              "rms": float(np.sqrt(np.mean(eeg.astype(np.float64) ** 2))),
              "unit": unit, "target_EEG_used": False,
              "visual_condition_quality": "not_established_by_this_smoke",
              "figure": figure}
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({
        "sample": str(args.sample.resolve()),
        "mapper_checkpoint": str(args.mapper_checkpoint.resolve()),
        "image_paths": images.tolist(), "mode": mode,
        "representation": unit, "subject": "sub-08"}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({
        "command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    }, indent=2) + "\n")
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["status", "n_images", "minimum", "maximum", "rms", "finite", "target_EEG_used"])
        writer.writeheader()
        writer.writerow({key: record[key] for key in writer.fieldnames})
    (out / "logs/run.jsonl").write_text(json.dumps(record) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
