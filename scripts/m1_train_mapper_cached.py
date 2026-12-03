"""M1.3 fixed-VAE mapper training with one temporary Train+Val ViT token file."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def encode_targets(vae, dataset, device, batch=32):
    parts = []
    for start in range(0, len(dataset.image_indices), batch):
        ids = dataset.image_indices[start:start + batch]
        eeg = torch.as_tensor(dataset.eeg[ids], dtype=torch.float32,
                              device=device).reshape(-1, 1, 63, 250)
        mu, _ = vae.encode(eeg)
        parts.append(mu.reshape(len(ids), 4, 4, 16, 63).mean(1).cpu())
    return torch.cat(parts)


class CachedPairs(Dataset):
    def __init__(self, cache_file, shape, start, stop, targets):
        self.tokens = np.memmap(cache_file, mode="r", dtype="float16", shape=tuple(shape))
        self.start = start
        self.stop = stop
        self.targets = targets
        if len(targets) != stop - start:
            raise ValueError("token and VAE target counts differ")

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        token = np.array(self.tokens[self.start + index], copy=True)
        return torch.from_numpy(token), self.targets[index]


@torch.no_grad()
def validate(mapper, loader, device):
    mapper.eval()
    error = count = 0.
    for tokens, target in loader:
        tokens = tokens.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            predicted = mapper(tokens)
        error += F.mse_loss(predicted.float(), target.float(), reduction="sum").item()
        count += target.numel()
    return error / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), default="sub-08")
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--cache-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    (out / "checkpoints").mkdir()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = json.loads(args.cache_manifest.read_text())
    if cache["split_sha256"] != EXPECTED_SPLIT_SHA or cache["shape"] != [14059, 257, 768]:
        raise ValueError("token cache protocol mismatch")
    if cache["train_count"] != 11578 or cache["val_count"] != 2481 or cache["holdout_included"]:
        raise ValueError("token cache split mismatch")
    cache_file = Path(cache["token_file"])
    if cache_file.stat().st_size != 14059 * 257 * 768 * 2:
        raise ValueError("token file length mismatch")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    if cache["image_indices"] != train.image_indices + val.image_indices:
        raise ValueError("token cache and EEG stimulus order mismatch")
    vae, vae_meta = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    if vae_meta.get("subject", args.subject) != args.subject:
        raise ValueError("VAE checkpoint belongs to a different subject")
    started = time.perf_counter()
    target_train = encode_targets(vae, train, device)
    target_val = encode_targets(vae, val, device)
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_loader = DataLoader(CachedPairs(cache_file, cache["shape"], 0, 11578,
                                          target_train), batch_size=args.batch,
                              shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(CachedPairs(cache_file, cache["shape"], 11578, 14059,
                                        target_val), batch_size=args.batch,
                            shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    model_config = {"token_dim": 768, "queries": 32, "layers": 4,
                    "width": 384, "heads": 6}
    mapper = ImageToEEGMeanLatent(**model_config).to(device)
    opt = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=1e-5)
    config = {"subject": args.subject, "vae_checkpoint": str(args.vae_checkpoint.resolve()),
              "vae_sha256": checksum(args.vae_checkpoint), "vae_epoch": vae_meta["epoch"],
              "vit_sha256": cache["vit_sha256"], "cache_manifest": str(args.cache_manifest.resolve()),
              "cache_paths_sha256": cache["paths_sha256"], "model": model_config,
              "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
              "lr": args.lr, "seed": args.seed,
              "objective": "four-trial mean frozen VAE mu, latent MSE only",
              "selection": "Val latent MSE", "cache_policy": "one temporary FP16 Train+Val token file",
              "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
              "holdout_accessed": False}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = math.inf
    wait = 0
    best_epoch = 0
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        mapper.train()
        train_error = n = 0.
        for tokens, target in train_loader:
            tokens = tokens.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predicted = mapper(tokens)
                loss = F.mse_loss(predicted.float(), target.float())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite mapper loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
            if not torch.isfinite(grad):
                raise FloatingPointError("nonfinite mapper gradient")
            opt.step()
            train_error += float(loss) * len(tokens)
            n += len(tokens)
        val_loss = validate(mapper, val_loader, device)
        row = {"epoch": epoch, "train_latent_mse": train_error / n,
               "val_latent_mse": val_loss, "seconds": time.perf_counter() - started}
        history.append(row)
        with (out / "logs/train.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if val_loss < best - 1e-5:
            best, best_epoch, wait = val_loss, epoch, 0
            torch.save({"state_dict": mapper.state_dict(), "model_config": model_config,
                        "subject": args.subject,
                        "vae_sha256": config["vae_sha256"],
                        "vit_sha256": cache["vit_sha256"],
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
    summary = {"status": "completed_val_early_stop" if wait >= args.patience else "completed_max_epochs",
               "best_epoch": best_epoch, "best_val_latent_mse": best,
               "epochs_run": len(history), "seconds": time.perf_counter() - started,
               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
               if device.type == "cuda" else None,
               "G2_correct_vs_mismatch": "not_yet_evaluated", "holdout_accessed": False}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "torch": torch.__version__, "seed": args.seed, "gpu": torch.cuda.get_device_name()
        if device.type == "cuda" else None}, indent=2) + "\n")


if __name__ == "__main__":
    main()
