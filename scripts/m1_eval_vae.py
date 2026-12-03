"""Unified M1.1 Val evaluation of a selected M1.2 checkpoint; no Holdout."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset
from eeg_pipeline.m1_metrics import score_rows
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_spatiotemporal_vae import kl_loss


def aggregate(parts):
    keys = parts[0][0]
    n = sum(len(row["mse"]) for row, _ in parts)
    return {**{key: sum(float(row[key].double().sum()) for row, _ in parts) / n
               for key in keys}, "n": n,
            "anomalies": {key: sum(count[key] for _, count in parts)
                          for key in parts[0][1]}}


@torch.no_grad()
def evaluate(model, ds, mean, device, sample):
    trial, stim = [], []
    per_stimulus = []
    posterior = []
    for start in range(0, len(ds.image_indices), 16):
        ids = ds.image_indices[start:start + 16]
        x = torch.as_tensor(ds.eeg[ids], dtype=torch.float32, device=device)
        y, mu, logvar = model(x.reshape(-1, 1, 63, 250), sample=sample)
        y = y[:, 0].reshape(len(ids), 4, 63, 250).cpu()
        truth = x.cpu()
        trial_ids = [i for i in ids for _ in range(4)]
        trial_rows = score_rows(y.reshape(-1, 63, 250), truth.reshape(-1, 63, 250),
                                prediction_ids=trial_ids, truth_ids=trial_ids,
                                unit="whitened_unitless", train_mean=mean)
        trial.append(trial_rows)
        stim_rows = score_rows(y.mean(1), truth.mean(1), prediction_ids=ids,
                               truth_ids=ids, unit="whitened_unitless", train_mean=mean)
        stim.append(stim_rows)
        per_stimulus.extend(zip(ids,
            trial_rows[0]["mse"].reshape(len(ids), 4).mean(1).tolist(),
            stim_rows[0]["mse"].tolist()))
        posterior.append((len(mu), float(kl_loss(mu, logvar)),
                          float(logvar.exp().mean()), float(mu.var(dim=0).mean())))
    count = sum(n for n, *_ in posterior)
    return {"single_trial": aggregate(trial), "stimulus_mean": aggregate(stim),
            "posterior": {"kl_per_element": sum(n * kl for n, kl, _, _ in posterior) / count,
                          "variance_mean": sum(n * v for n, _, v, _ in posterior) / count,
                          "mu_across_sample_variance_batch_mean": sum(n * v for n, _, _, v in posterior) / count},
            "sampled_latent": sample}, per_stimulus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), default="sub-08")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_m1_vae(args.checkpoint, train.channel_names, device)
    if ck.get("subject", args.subject) != args.subject:
        raise ValueError("VAE checkpoint belongs to a different subject")
    total = torch.zeros(63, 250, dtype=torch.float64)
    for start in range(0, len(train.image_indices), 64):
        ids = train.image_indices[start:start + 64]
        total += torch.as_tensor(train.eeg[ids]).double().sum((0, 1))
    mean = (total / (len(train.image_indices) * 4)).float()
    fixed, rows = evaluate(model, val, mean, device, False)
    random, _ = evaluate(model, val, mean, device, True)
    summary = {"subject": args.subject, "fixed_mu": fixed, "random_latent": random,
               "checkpoint": str(args.checkpoint.resolve()), "epoch": ck["epoch"],
               "holdout_accessed": False, "evidence_level": "exploratory_shared_upstream_whitening"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "results.csv").open("w", newline="") as handle:
        fields = ["mode", "view", "n", "mse", "pearson", "cosine", "r2",
                  "psd_log10_mae_2_30", "spatial_cov_cosine", "amplitude_ratio"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for mode, result in (("fixed_mu", fixed), ("random_latent", random)):
            for view in ("single_trial", "stimulus_mean"):
                writer.writerow({"mode": mode, "view": view,
                                 **{key: result[view].get(key) for key in fields
                                    if key not in ("mode", "view")}})
    with (args.output / "per_stimulus_mse.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_index", "single_trial_mse", "stimulus_mean_mse"))
        writer.writerows(rows)
    print(json.dumps({"epoch": ck["epoch"], "fixed": fixed["single_trial"],
                      "posterior": fixed["posterior"]}))


if __name__ == "__main__":
    main()
