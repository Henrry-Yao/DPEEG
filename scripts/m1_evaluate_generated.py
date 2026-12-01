"""M1.5 evaluation of saved image-only outputs on E04 Val, grouped by stimulus.

Only Val is supported here; this script cannot be used to tune on Holdout.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA
from eeg_pipeline.m1_metrics import evaluate_generation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", type=Path, action="append", required=True,
                    help="one output from scripts/m1_generate.py per draw")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    (args.output / "logs").mkdir(parents=True)
    (args.output / "figures").mkdir()
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    image_to_index = {str(val.images[i, 0]): i for i in val.image_indices}
    draws = []
    paths = None
    seeds = []
    for source in args.prediction:
        with np.load(source, allow_pickle=False) as record:
            if str(record["unit"]) != "whitened_unitless" or str(record["subject"]) != "sub-08":
                raise ValueError("prediction signal representation mismatch")
            if list(record["channel_names"]) != val.channel_names:
                raise ValueError("prediction channel order mismatch")
            if not np.allclose(record["times_seconds"], val.times, atol=1e-6):
                raise ValueError("prediction time axis mismatch")
            current_paths = list(map(str, record["image_paths"]))
            if paths is None:
                paths = current_paths
            elif current_paths != paths:
                raise ValueError("draws must contain identical ordered image paths")
            waveform = np.asarray(record["eeg"], dtype=np.float32)
            if waveform.shape != (len(paths), 63, 250) or not np.isfinite(waveform).all():
                raise ValueError("invalid generated EEG")
            draws.append(waveform)
            seeds.append(int(record["seed"]))
    if len(set(paths)) != len(paths) or any(path not in image_to_index for path in paths):
        raise ValueError("predictions must cover unique E04 Val stimuli only")
    ids = [image_to_index[path] for path in paths]
    truth = np.asarray(val.eeg[ids], dtype=np.float32)
    generated = np.stack(draws, axis=1)
    total = torch.zeros(63, 250, dtype=torch.float64)
    for start in range(0, len(train.image_indices), 64):
        total += torch.as_tensor(train.eeg[train.image_indices[start:start + 64]]).double().sum((0, 1))
    train_mean = (total / (len(train.image_indices) * 4)).float()
    result = evaluate_generation(generated, truth, ids, unit="whitened_unitless",
                                 train_mean=train_mean)
    with (args.output / "results.csv").open("w", newline="") as handle:
        fields = ["view", "n", "mse", "pearson", "cosine", "r2",
                  "psd_log10_mae_2_30", "spatial_cov_cosine", "amplitude_ratio"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for view in ("generated_sample_vs_true_mean", "generated_mean_vs_true_mean"):
            writer.writerow({"view": view, **{key: result[view].get(key)
                                                for key in fields if key != "view"}})
    summary = {"status": "exploratory_Val_generation_evaluation",
               "scores": result, "seeds": seeds, "stimuli": len(ids),
               "holdout_accessed": False,
               "signal_representation": "legacy_whitened_exploratory"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "config.json").write_text(json.dumps({"predictions": [str(p.resolve()) for p in args.prediction],
        "split": "Val", "split_sha256": EXPECTED_SPLIT_SHA,
        "statistics": "per [63,250] then independent stimulus aggregation",
        "truth_view": "four-trial stimulus mean"}, indent=2) + "\n")
    (args.output / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(), "torch": torch.__version__}, indent=2) + "\n")
    (args.output / "logs/evaluate.jsonl").write_text(json.dumps(summary) + "\n")
    print(json.dumps({"stimuli": len(ids), "draws": len(draws),
        "MSE_generated_mean": result["generated_mean_vs_true_mean"]["mse"]}))


if __name__ == "__main__":
    main()
