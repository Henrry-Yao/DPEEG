"""Val-only waveform evaluation for the frozen-VAE ViT mapper."""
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
from eeg_pipeline.m1_metrics import fixed_image_mismatch
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from scripts.m1_rn50_latent_ridge import score


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), default="sub-08")
    parser.add_argument("--mapper-checkpoint", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    manifest = json.loads(args.cache_manifest.read_text())
    if manifest["split_sha256"] != EXPECTED_SPLIT_SHA or manifest["holdout_included"]:
        raise ValueError("cache split mismatch or Holdout included")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    if manifest["image_indices"] != train.image_indices + val.image_indices:
        raise ValueError("cached image and EEG stimulus pairing mismatch")
    if manifest["shape"] != [14059, 257, 768]:
        raise ValueError("unexpected token shape")
    checkpoint = torch.load(args.mapper_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("subject", args.subject) != args.subject:
        raise ValueError("Mapper checkpoint belongs to a different subject")
    if checkpoint["vae_sha256"] != sha256(args.vae_checkpoint):
        raise ValueError("mapper and VAE checkpoints differ")
    if checkpoint["vit_sha256"] != manifest["vit_sha256"]:
        raise ValueError("mapper and visual encoder differ")
    if checkpoint["representation"] != LABEL or checkpoint["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise ValueError("mapper signal protocol mismatch")
    mapper = ImageToEEGMeanLatent(**checkpoint["model_config"]).to(device)
    mapper.load_state_dict(checkpoint["state_dict"])
    mapper.eval()
    vae, vae_meta = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    if vae_meta.get("subject", args.subject) != args.subject:
        raise ValueError("VAE checkpoint belongs to a different subject")
    token_file = Path(manifest["token_file"])
    if token_file.stat().st_size != 14059 * 257 * 768 * 2:
        raise ValueError("truncated token file")
    tokens = np.memmap(token_file, mode="r", dtype="float16", shape=tuple(manifest["shape"]))
    predicted = []
    with torch.no_grad():
        for start in range(11578, 14059, args.batch):
            piece = torch.from_numpy(np.array(tokens[start:start + args.batch], copy=True)).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                latent = mapper(piece)
            waveform = vae.decode(latent.float())[:, 0]
            if not torch.isfinite(waveform).all():
                raise FloatingPointError("nonfinite generated EEG")
            predicted.append(waveform.cpu())
    pred = torch.cat(predicted)
    if pred.shape != (2481, 63, 250):
        raise ValueError("unexpected generated EEG shape")
    train_sum = torch.zeros(63, 250, dtype=torch.float64)
    for start in range(0, len(train.image_indices), 64):
        ids = train.image_indices[start:start + 64]
        train_sum += torch.as_tensor(train.eeg[ids]).double().sum((0, 1))
    train_mean = (train_sum / (len(train.image_indices) * 4)).float()
    wrong_order = fixed_image_mismatch(val.image_indices, args.seed)
    waveforms = {
        "Train_mean": train_mean[None].expand(2481, -1, -1),
        "ViT_mapper_correct": pred,
        "ViT_mapper_wrong": pred[wrong_order],
    }
    scores, per_stimulus = {}, {}
    for name, waveform in waveforms.items():
        scores[name], per_stimulus[name] = score(waveform, val, train_mean)
    advantage = per_stimulus["ViT_mapper_wrong"] - per_stimulus["ViT_mapper_correct"]
    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, 2481, size=(2000, 2481))
    interval = np.quantile(advantage[indices].mean(1), [0.025, 0.975]).tolist()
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
    summary = {"status": "exploratory_val_image_condition_evaluation",
               "subject": args.subject,
               "scores": scores, "wrong_minus_correct_MSE": float(advantage.mean()),
               "wrong_minus_correct_MSE_CI95": interval,
               "mapper_best_epoch": checkpoint["epoch"],
               "mapper_best_val_latent_mse": checkpoint["val_latent_mse"],
               "holdout_accessed": False, "train_only_upstream_whitening": False,
               "seconds": time.perf_counter() - started}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({
        "subject": args.subject,
        "mapper_checkpoint": str(args.mapper_checkpoint.resolve()),
        "mapper_sha256": sha256(args.mapper_checkpoint),
        "vae_checkpoint": str(args.vae_checkpoint.resolve()),
        "vae_sha256": sha256(args.vae_checkpoint),
        "token_cache_manifest": str(args.cache_manifest.resolve()),
        "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
        "condition_mismatch": "fixed derangement of Val stimuli", "seed": args.seed,
        "model_selection": "Val latent MSE during training, not waveform MSE"}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({
        "command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "torch": torch.__version__, "seed": args.seed,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }, indent=2) + "\n")
    (out / "logs/run.jsonl").write_text(json.dumps({
        "wrong_minus_correct_MSE": summary["wrong_minus_correct_MSE"],
        "interval": interval, "scores": scores}) + "\n")
    print(json.dumps({"wrong_minus_correct_MSE": summary["wrong_minus_correct_MSE"],
                      "CI95": interval, "scores": {key: value["stimulus_mean"]["mse"]
                                                      for key, value in scores.items()}}))


if __name__ == "__main__":
    main()
