"""M1.3 low-cost RN50 global-feature -> frozen M1.2 mu -> EEG baseline.

Train/Val only, fixed alpha, no Holdout access, no retraining the visual encoder.
This is not the ViT-L/14 Q-Former primary model.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_metrics import fixed_image_mismatch, score_rows
from eeg_pipeline.m1_vae_interface import load_m1_vae


def encode_stimuli(model, dataset, device, batch=32):
    mu_all = []
    with torch.no_grad():
        for start in range(0, len(dataset.image_indices), batch):
            ids = dataset.image_indices[start:start + batch]
            eeg = torch.as_tensor(dataset.eeg[ids], dtype=torch.float32,
                                  device=device).reshape(-1, 1, 63, 250)
            mu, _ = model.encode(eeg)
            mu_all.append(mu.reshape(len(ids), 4, -1).mean(1).cpu())
    return torch.cat(mu_all)


def decode_stimuli(model, flat_latent, device, batch=64):
    outputs = []
    with torch.no_grad():
        for chunk in flat_latent.split(batch):
            latent = chunk.to(device).reshape(-1, 4, 16, 63)
            outputs.append(model.decode(latent)[:, 0].cpu())
    return torch.cat(outputs)


def score(pred, dataset, train_mean):
    totals = {"single_trial": {}, "stimulus_mean": {}}
    n = {"single_trial": 0, "stimulus_mean": 0}
    anomalies = {"single_trial": {}, "stimulus_mean": {}}
    mse_per_stimulus = []
    for start in range(0, len(dataset.image_indices), 32):
        ids = dataset.image_indices[start:start + 32]
        y = torch.as_tensor(dataset.eeg[ids], dtype=torch.float32)
        p = pred[start:start + len(ids)]
        for view in ("single_trial", "stimulus_mean"):
            if view == "single_trial":
                pi = p[:, None].expand_as(y).reshape(-1, 63, 250)
                yi = y.reshape(-1, 63, 250)
                row_ids = [i for i in ids for _ in range(4)]
            else:
                pi, yi, row_ids = p, y.mean(1), ids
            rows, counts = score_rows(pi, yi, prediction_ids=row_ids,
                                      truth_ids=row_ids, unit="whitened_unitless",
                                      train_mean=train_mean)
            if view == "stimulus_mean":
                mse_per_stimulus.extend(rows["mse"].tolist())
            n[view] += len(pi)
            for key, values in rows.items():
                totals[view][key] = totals[view].get(key, 0.) + float(values.double().sum())
            for key, value in counts.items():
                anomalies[view][key] = anomalies[view].get(key, 0) + value
    result = {view: {**{key: value / n[view] for key, value in totals[view].items()},
                     "n": n[view], "anomalies": anomalies[view]}
              for view in totals}
    return result, np.asarray(mse_per_stimulus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=10.)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = ap.parse_args()
    if args.alpha != 10.:
        raise ValueError("predeclared fixed Ridge alpha is 10")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    vae, vae_ck = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    features_path = ROOT / "expresult/E12/features_RN50_blur.pt"
    record = torch.load(features_path, map_location="cpu", weights_only=False)
    paths = [str(train.images[i, 0]) for i in train.image_indices] + [
        str(val.images[i, 0]) for i in val.image_indices]
    path_sha = hashlib.sha256("\n".join(paths).encode()).hexdigest()
    if record["train_count"] != len(train.image_indices) or record["paths_sha256"] != path_sha:
        raise ValueError("visual feature cache does not match E04 image order")
    x = record["features"].float().to(device)
    if x.shape != (len(paths), 1024) or not torch.isfinite(x).all():
        raise ValueError("invalid RN50 feature cache")
    target_train = encode_stimuli(vae, train, device).to(device)
    xtrain, xval = x[:len(train.image_indices)], x[len(train.image_indices):]
    xm, ym = xtrain.mean(0, keepdim=True), target_train.mean(0, keepdim=True)
    xc = xtrain - xm
    gram = xc.T @ xc + args.alpha * torch.eye(1024, device=device)
    beta = torch.linalg.solve(gram, xc.T @ (target_train - ym))
    pred_latent = (xval - xm) @ beta + ym
    wrong_order = fixed_image_mismatch(val.image_indices, args.seed)
    pred = decode_stimuli(vae, pred_latent, device)
    wrong = pred[wrong_order]
    train_sum = torch.zeros(63, 250, dtype=torch.float64)
    for start in range(0, len(train.image_indices), 64):
        ids = train.image_indices[start:start + 64]
        train_sum += torch.as_tensor(train.eeg[ids]).double().sum((0, 1))
    train_mean = (train_sum / (len(train.image_indices) * 4)).float()
    baseline = train_mean[None].expand(len(val.image_indices), -1, -1)
    scores = {}
    per_stimulus = {}
    for name, waveform in (("Train_mean", baseline), ("RN50_Ridge_correct", pred),
                           ("RN50_Ridge_wrong", wrong)):
        scores[name], per_stimulus[name] = score(waveform, val, train_mean)
    rng = np.random.default_rng(args.seed)
    advantage = per_stimulus["RN50_Ridge_wrong"] - per_stimulus["RN50_Ridge_correct"]
    resamples = rng.integers(0, len(advantage), size=(2000, len(advantage)))
    interval = np.quantile(advantage[resamples].mean(1), [0.025, 0.975]).tolist()
    with (out / "results.csv").open("w", newline="") as handle:
        fields = ["group", "view", "n", "mse", "pearson", "cosine", "r2",
                  "psd_log10_mae_2_30", "spatial_cov_cosine", "amplitude_ratio"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group, views in scores.items():
            for view, metrics in views.items():
                writer.writerow({"group": group, "view": view,
                                 **{key: metrics.get(key) for key in fields
                                    if key not in ("group", "view")}})
    run_summary_path = args.vae_checkpoint.resolve().parents[1] / "summary.json"
    selected = False
    if run_summary_path.is_file():
        run_summary = json.loads(run_summary_path.read_text())
        selected = run_summary.get("best_epoch") == vae_ck["epoch"] and str(
            run_summary.get("status", "")).startswith("completed_")
    summary = {"status": "exploratory_global_RN50_baseline", "scores": scores,
               "wrong_minus_correct_MSE": float(advantage.mean()),
               "wrong_minus_correct_MSE_CI95": interval,
               "G2_for_ViT_QFormer": "not_tested", "vae_epoch": vae_ck["epoch"],
               "vae_selection_status": "selected_Val" if selected else "interim",
               "holdout_accessed": False, "train_only_upstream_whitening": False,
               "seconds": time.perf_counter() - started}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({"alpha": args.alpha, "seed": args.seed,
        "features": str(features_path), "vae": str(args.vae_checkpoint.resolve()),
        "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
        "condition_mismatch": "fixed derangement of Val stimuli",
        "target_latent": "mean of four frozen VAE mu per Train stimulus"}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}, indent=2) + "\n")
    (out / "logs/run.jsonl").write_text(json.dumps({"scores": scores,
        "wrong_minus_correct_MSE": summary["wrong_minus_correct_MSE"]}) + "\n")
    print(json.dumps({"wrong_minus_correct_MSE": summary["wrong_minus_correct_MSE"],
                      "CI95": interval, "scores": {k: v["stimulus_mean"]["mse"]
                                                     for k, v in scores.items()}}))


if __name__ == "__main__":
    main()
