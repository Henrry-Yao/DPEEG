"""M1.3 on-the-fly ViT-L/14 to frozen VAE-mu mapper training.

Requires a local visual checkpoint and a selected M1.2 VAE. Train/Val only.
The script is not run until the G1 checkpoint has been frozen.
"""
import argparse
import csv
import hashlib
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
from eeg_pipeline.m1_image_pairs import StimulusImageEEG
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_targets(batch, vae, device, visual):
    pixels = batch["image"].to(device, non_blocking=True)
    eeg_trials = batch["eeg_trials"].to(device, non_blocking=True)
    b = len(pixels)
    with torch.no_grad():
        tokens = visual(pixels)
        mu, _ = vae.encode(eeg_trials.reshape(b * 4, 1, 63, 250))
        target_mu = mu.reshape(b, 4, 4, 16, 63).mean(1)
    return tokens, target_mu


@torch.no_grad()
def validate(mapper, vae, visual, loader, device):
    mapper.eval()
    latent_error = waveform_error = count_latent = count_waveform = 0.
    for batch in loader:
        tokens, target_mu = paired_targets(batch, vae, device, visual)
        prediction_mu = mapper(tokens)
        latent_error += F.mse_loss(prediction_mu, target_mu, reduction="sum").item()
        count_latent += target_mu.numel()
        generated = vae.decode(prediction_mu)
        target_wave = batch["eeg_trials"].to(device).mean(1)[:, None]
        waveform_error += F.mse_loss(generated, target_wave, reduction="sum").item()
        count_waveform += target_wave.numel()
    return {"val_latent_mse": latent_error / count_latent,
            "val_stimulus_mean_eeg_mse": waveform_error / count_waveform}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--vit-checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accumulation", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    if not args.vit_checkpoint.is_file():
        raise FileNotFoundError("local pretrained ViT-L/14 checkpoint required")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    (out / "checkpoints").mkdir()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    images = ROOT.parent / "data/things-eeg/Image_set_Resize"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    assert set(train.image_indices).isdisjoint(val.image_indices)
    vae, vae_meta = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    visual = FrozenViTL14Tokens(args.vit_checkpoint, device)
    train_loader = DataLoader(StimulusImageEEG(train, images, visual.preprocess),
                              batch_size=args.batch, shuffle=True, num_workers=0,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(StimulusImageEEG(val, images, visual.preprocess),
                            batch_size=args.batch, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    model_config = {"token_dim": 768, "queries": 32, "layers": 4,
                    "width": 384, "heads": 6}
    mapper = ImageToEEGMeanLatent(**model_config).to(device)
    opt = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=1e-5)
    config = {"subject": "sub-08", "vae_checkpoint": str(args.vae_checkpoint.resolve()),
              "vae_sha256": checksum(args.vae_checkpoint), "vae_epoch": vae_meta["epoch"],
              "vit_checkpoint": str(args.vit_checkpoint.resolve()),
              "vit_sha256": checksum(args.vit_checkpoint), "model": model_config,
              "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
              "accumulation": args.accumulation, "lr": args.lr, "seed": args.seed,
              "objective": "stimulus mean of 4 frozen VAE mu, latent MSE only",
              "selection": "Val latent MSE", "visual_feature_policy": "on_the_fly_no_full_cache",
              "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
              "holdout_accessed": False}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = math.inf
    wait = 0
    best_epoch = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        mapper.train()
        opt.zero_grad(set_to_none=True)
        sum_loss = n = 0.
        for step, batch in enumerate(train_loader):
            tokens, target_mu = paired_targets(batch, vae, device, visual)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                prediction_mu = mapper(tokens)
                loss = F.mse_loss(prediction_mu.float(), target_mu.float())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite mapper loss")
            (loss / args.accumulation).backward()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(train_loader):
                norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite mapper gradient")
                opt.step()
                opt.zero_grad(set_to_none=True)
            sum_loss += float(loss) * len(tokens)
            n += len(tokens)
        metrics = validate(mapper, vae, visual, val_loader, device)
        row = {"epoch": epoch, "train_latent_mse": sum_loss / n,
               **metrics, "seconds": time.perf_counter() - started}
        history.append(row)
        with (out / "logs/train.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if metrics["val_latent_mse"] < best - 1e-5:
            best = metrics["val_latent_mse"]
            best_epoch = epoch
            wait = 0
            torch.save({"state_dict": mapper.state_dict(), "model_config": model_config,
                        "vae_sha256": config["vae_sha256"],
                        "vit_sha256": config["vit_sha256"],
                        "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
                        "epoch": epoch, "val_latent_mse": best},
                       out / "checkpoints/mapper_best.pt")
        else:
            wait += 1
        if wait >= args.patience:
            break
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {"status": "trained_Val_selected_exploratory", "best_epoch": best_epoch,
               "best_val_latent_mse": best,
               "G2_correct_vs_mismatch": "requires separate fixed-condition evaluation",
               "holdout_accessed": False, "seconds": time.perf_counter() - started}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name()
        if device.type == "cuda" else None}, indent=2) + "\n")


if __name__ == "__main__":
    main()
