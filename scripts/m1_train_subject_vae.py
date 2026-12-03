"""Train the M1 rank64 variational EEG autoencoder for one subject.

Matches the selected sub-08 recipe: eight warmup epochs followed by a new
AdamW phase, with checkpoint selection on E04 Val. Never opens Test/Holdout.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from models.m1_spatiotemporal_vae import kl_loss
from models.m1_spatiotemporal_vae_rank64 import SpatialTemporalVAERank64


def train_epoch(model, loader, optimizer, device, beta):
    model.train()
    rec_sum = kl_sum = count = 0.0
    for batch in loader:
        eeg = batch["eeg"].to(device, non_blocking=True)[:, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            reconstructed, mu, logvar = model(eeg, sample=True)
            rec = F.mse_loss(reconstructed.float(), eeg.float())
            kl = kl_loss(mu.float(), logvar.float())
            loss = rec + beta * kl
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite VAE training loss")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("nonfinite VAE gradient")
        optimizer.step()
        rec_sum += float(rec) * len(eeg)
        kl_sum += float(kl) * len(eeg)
        count += len(eeg)
    return rec_sum / count, kl_sum / count


@torch.no_grad()
def validation_mse(model, loader, device):
    model.eval()
    error = elements = 0.0
    for batch in loader:
        eeg = batch["eeg"].to(device, non_blocking=True)[:, None]
        reconstructed = model(eeg, sample=False)[0]
        error += F.mse_loss(reconstructed.float(), eeg.float(), reduction="sum").item()
        elements += eeg.numel()
    return error / elements


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-total-epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.max_total_epochs < 9:
        raise ValueError("the two-phase M1 recipe requires at least nine epochs")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "checkpoints").mkdir()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    if len(train.image_indices) != 11578 or len(val.image_indices) != 2481:
        raise ValueError("unexpected E04 Train/Val sizes")
    if set(train.image_indices) & set(val.image_indices):
        raise ValueError("overlapping E04 Train/Val stimuli")
    model = SpatialTemporalVAERank64(train.channel_names, variational=True).to(device)
    config = {"subject": args.subject, "representation": LABEL,
              "split_sha256": EXPECTED_SPLIT_SHA, "architecture": "SpatialTemporalVAERank64",
              "latent_shape": [4, 16, 63], "seed": args.seed,
              "phase1": {"epochs": 8, "batch": 256, "lr": 3e-4,
                         "beta_target": .01, "kl_warmup_epochs": 6},
              "phase2": {"max_total_epochs": args.max_total_epochs, "batch": 64,
                         "lr": 1e-4, "beta": .01, "patience": 10,
                         "min_delta": 1e-5, "optimizer_state_resumed": False},
              "selection": "Val deterministic-mu single-trial MSE",
              "test_accessed": False, "holdout_accessed": False}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name()
        if device.type == "cuda" else None}, indent=2) + "\n")
    started = time.perf_counter()
    history = []
    best = math.inf
    best_epoch = 0
    checkpoint = out / "checkpoints/V2_best.pt"
    for phase, start_epoch, end_epoch, batch_size, learning_rate in (
            ("warmup", 1, 8, 256, 3e-4),
            ("continue", 9, args.max_total_epochs, 64, 1e-4)):
        if phase == "continue":
            selected = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(selected["state_dict"])
            best, best_epoch = selected["val_mse"], selected["epoch"]
        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=device.type == "cuda")
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=device.type == "cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                      weight_decay=1e-4)
        bad_epochs = 0
        for epoch in range(start_epoch, end_epoch + 1):
            beta = .01 * min(1., epoch / 6) if phase == "warmup" else .01
            rec, kl = train_epoch(model, train_loader, optimizer, device, beta)
            val_mse = validation_mse(model, val_loader, device)
            row = {"phase": phase, "epoch": epoch, "train_mse": rec,
                   "train_kl": kl, "val_mse": val_mse, "beta": beta,
                   "elapsed_seconds": time.perf_counter() - started}
            history.append(row)
            with (out / "logs/train.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if val_mse < best - 1e-5:
                best, best_epoch, bad_epochs = val_mse, epoch, 0
                torch.save({"state_dict": model.state_dict(),
                            "channel_names": train.channel_names, "variational": True,
                            "epoch": epoch, "val_mse": best, "beta_target": .01,
                            "seed": args.seed, "subject": args.subject,
                            "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA},
                           checkpoint)
            elif phase == "continue":
                bad_epochs += 1
            if phase == "continue" and bad_epochs >= 10:
                break
    with (out / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    result = {"status": "trained_val_selected", "subject": args.subject,
              "best_epoch": best_epoch, "best_val_mse": best,
              "epochs_run": len(history), "checkpoint": str(checkpoint),
              "seconds": time.perf_counter() - started,
              "test_accessed": False, "holdout_accessed": False}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
