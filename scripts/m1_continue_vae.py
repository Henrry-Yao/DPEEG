"""Continue the M1.2 exploratory VAE to Val early stopping, without Holdout access.

The earlier checkpoint stores model weights but no optimizer state. This is a
new AdamW phase, not an exact optimizer-state resume.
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
from models.m1_spatiotemporal_vae_rank64 import SpatialTemporalVAERank64
from models.m1_spatiotemporal_vae import kl_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), default="sub-08")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-total-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"independent run directory must be empty: {out}")
    (out / "logs").mkdir(parents=True)
    (out / "checkpoints").mkdir()
    (out / "figures").mkdir()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    assert set(train.image_indices).isdisjoint(val.image_indices)
    source = torch.load(args.source, map_location="cpu", weights_only=False)
    if source.get("subject", args.subject) != args.subject:
        raise ValueError("source VAE checkpoint belongs to a different subject")
    assert source["representation"] == LABEL
    assert source["split_sha256"] == EXPECTED_SPLIT_SHA
    assert source["channel_names"] == train.channel_names
    assert source["variational"] is True
    model = SpatialTemporalVAERank64(train.channel_names, variational=True).to(device)
    model.load_state_dict(source["state_dict"])
    start_epoch = int(source["epoch"])
    if args.max_total_epochs <= start_epoch:
        raise ValueError("max total epochs must exceed source epoch")
    tr_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0,
                           pin_memory=device.type == "cuda")
    va_loader = DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=0,
                           pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    config = {"subject": args.subject, "source": str(args.source.resolve()), "source_epoch": start_epoch,
              "optimizer_state_resumed": False, "max_total_epochs": args.max_total_epochs,
              "patience": args.patience, "min_delta": args.min_delta, "batch": args.batch,
              "lr": args.lr, "beta": args.beta, "seed": args.seed,
              "selection": "Val deterministic-mu single-trial MSE",
              "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "holdout_accessed": False}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = float(source["val_mse"])
    best_epoch = start_epoch
    patience_count = 0
    history = []
    started = time.perf_counter()
    log_path = out / "logs/train.jsonl"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch + 1, args.max_total_epochs + 1):
        model.train()
        sum_rec = sum_kl = n = 0.0
        max_grad = 0.0
        for batch in tr_loader:
            x = batch["eeg"].to(device, non_blocking=True)[:, None]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, mu, logvar = model(x, sample=True)
                rec = F.mse_loss(pred.float(), x.float())
                kl = kl_loss(mu.float(), logvar.float())
                loss = rec + args.beta * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad):
                raise FloatingPointError("nonfinite gradient")
            max_grad = max(max_grad, float(grad))
            opt.step()
            count = x.shape[0]
            sum_rec += float(rec) * count
            sum_kl += float(kl) * count
            n += count
        model.eval()
        ss = count_values = kl_sum = posterior_var_sum = mu_var_sum = 0.0
        with torch.no_grad():
            for batch in va_loader:
                x = batch["eeg"].to(device, non_blocking=True)[:, None]
                pred, mu, logvar = model(x, sample=False)
                ss += F.mse_loss(pred, x, reduction="sum").item()
                count_values += x.numel()
                kl_sum += float(kl_loss(mu, logvar)) * x.shape[0]
                posterior_var_sum += float(logvar.exp().mean()) * x.shape[0]
                mu_var_sum += float(mu.var(dim=0).mean()) * x.shape[0]
        val_mse = ss / count_values
        row = {"epoch": epoch, "train_mse": sum_rec / n, "train_kl": sum_kl / n,
               "val_mse": val_mse, "val_kl": kl_sum / len(val),
               "val_posterior_variance": posterior_var_sum / len(val),
               "val_mu_across_sample_variance": mu_var_sum / len(val),
               "max_gradient_norm_before_clip": max_grad,
               "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        if val_mse < best - args.min_delta:
            best, best_epoch, patience_count = val_mse, epoch, 0
            torch.save({"state_dict": model.state_dict(), "channel_names": train.channel_names,
                        "subject": args.subject,
                        "variational": True, "epoch": epoch, "val_mse": best,
                        "beta_target": args.beta, "seed": args.seed,
                        "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
                        "source_checkpoint": str(args.source.resolve())},
                       out / "checkpoints/V2_best.pt")
        else:
            patience_count += 1
        if patience_count >= args.patience:
            break
    (out / "history.csv").write_text("", encoding="utf-8")
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    result = {"status": "completed_val_early_stop" if patience_count >= args.patience else "completed_max_epochs",
              "subject": args.subject,
              "source_epoch": start_epoch, "epochs_run": len(history),
              "best_epoch": best_epoch, "best_val_mse": best,
              "source_val_mse": float(source["val_mse"]),
              "improved": best_epoch > start_epoch,
              "checkpoint": str(out / "checkpoints/V2_best.pt") if best_epoch > start_epoch else str(args.source.resolve()),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "seconds": time.perf_counter() - started,
              "holdout_accessed": False, "evidence_level": "exploratory_shared_upstream_whitening"}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "results.csv").write_text(
        "metric,value\nsource_val_mse," + str(result["source_val_mse"]) +
        "\nbest_val_mse," + str(best) + "\nbest_epoch," + str(best_epoch) + "\n")
    info = {"command": " ".join(sys.argv),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
