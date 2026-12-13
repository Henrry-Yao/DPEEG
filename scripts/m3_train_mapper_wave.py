"""M3.2.2/3 matched-budget L1-L4 Mapper fine-tuning on sub-08.

Starts all arms from the same frozen M1 Mapper checkpoint. VAE weights are
frozen, while decoder gradients flow into the Mapper. Checkpoint selection
uses a fixed Val subset disjoint from the 200-image reporting subset.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_metrics import fixed_image_mismatch, image_specific_scores, score_rows
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from scripts.m1_train_mapper_cached import checksum

VAE = ROOT / "expresult/M1.2/run_20261127_continue_beta01/checkpoints/V2_best.pt"
MAPPER = ROOT / "expresult/M1.3/run_20261127_vit_mapper_cached/checkpoints/mapper_best.pt"
CACHE = ROOT / "expresult/M3.2/vit_cache/cache_manifest.json"


class Pairs(Dataset):
    def __init__(self, token_file, shape, positions, latent, waveform):
        self.tokens = np.memmap(token_file, mode="r", dtype="float16", shape=tuple(shape))
        self.positions = list(positions)
        self.latent = latent
        self.waveform = waveform
        if len(self.positions) != len(latent) or len(latent) != len(waveform):
            raise ValueError("token and target lengths differ")

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        token = np.array(self.tokens[self.positions[index]], copy=True)
        return torch.from_numpy(token), self.latent[index], self.waveform[index]


@torch.no_grad()
def targets(vae, dataset, device, batch=32):
    latents, waves = [], []
    for start in range(0, len(dataset.image_indices), batch):
        ids = dataset.image_indices[start:start + batch]
        trials = torch.as_tensor(dataset.eeg[ids], dtype=torch.float32, device=device)
        mu, _ = vae.encode(trials.reshape(-1, 1, 63, 250))
        latents.append(mu.reshape(len(ids), 4, 4, 16, 63).mean(1).cpu())
        waves.append(trials.mean(1).cpu())
    return torch.cat(latents), torch.cat(waves)


def corr_loss(pred, target):
    p = pred.flatten(1).float()
    y = target.flatten(1).float()
    p = p - p.mean(1, keepdim=True)
    y = y - y.mean(1, keepdim=True)
    return (1 - F.cosine_similarity(p, y, dim=1, eps=1e-8)).mean()


@torch.no_grad()
def validate(mapper, vae, loader, device):
    mapper.eval()
    total_mse = total_corr = n = 0.0
    for tokens, _, waveform in loader:
        tokens = tokens.to(device)
        waveform = waveform.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = vae.decode(mapper(tokens))[:, 0]
        total_mse += F.mse_loss(pred.float(), waveform, reduction="sum").item()
        total_corr += (1 - corr_loss(pred, waveform)).item() * len(tokens)
        n += len(tokens)
    return {"mse": total_mse / (n * 63 * 250), "pearson": total_corr / n}


@torch.no_grad()
def evaluate(mapper, vae, loader, device, image_ids, mismatch):
    mapper.eval()
    waves, truths = [], []
    for tokens, _, waveform in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = vae.decode(mapper(tokens.to(device)))[:, 0]
        waves.append(pred.float().cpu())
        truths.append(waveform)
    pred = torch.cat(waves)
    truth = torch.cat(truths)

    def score(wave):
        metrics, anomalies = score_rows(wave, truth, prediction_ids=image_ids,
                                         truth_ids=image_ids, unit="whitened_unitless")
        return {**{name: float(values.double().mean()) for name, values in metrics.items()},
                **image_specific_scores(wave, truth, image_ids), "anomalies": anomalies}

    return {"correct": score(pred), "wrong": score(pred[mismatch])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=("L1", "L2", "L3", "L4"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, default=CACHE)
    parser.add_argument("--vae-checkpoint", type=Path, default=VAE)
    parser.add_argument("--initial-mapper", type=Path, default=MAPPER)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wave-weight", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=0.1)
    parser.add_argument("--specific-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch < 1 or args.lr <= 0 or args.wave_weight < 0
            or args.corr_weight < 0 or args.specific_weight < 0):
        raise ValueError("invalid predeclared budget or loss weights")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = json.loads(args.cache_manifest.read_text())
    if cache["shape"] != [14059, 257, 768] or cache["train_count"] != 11578 or cache["val_count"] != 2481:
        raise ValueError("ViT cache shape or split mismatch")
    if cache["split_sha256"] != EXPECTED_SPLIT_SHA or cache["holdout_included"]:
        raise ValueError("ViT cache split mismatch")
    token_file = Path(cache["token_file"])
    if token_file.stat().st_size != 14059 * 257 * 768 * 2:
        raise ValueError("ViT cache file incomplete")
    ck = torch.load(args.initial_mapper, map_location="cpu", weights_only=False)
    if ck.get("subject", "sub-08") != "sub-08" or ck["vae_sha256"] != checksum(args.vae_checkpoint):
        raise ValueError("initial Mapper and VAE mismatch")
    if ck["vit_sha256"] != cache["vit_sha256"] or ck["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise ValueError("initial Mapper and ViT cache mismatch")
    if ck["representation"] != LABEL:
        raise ValueError("representation mismatch")

    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    if cache["image_indices"] != train.image_indices + val.image_indices:
        raise ValueError("cache token order mismatch")
    vae, vae_ck = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    if vae_ck.get("subject", "sub-08") != "sub-08":
        raise ValueError("VAE subject mismatch")
    train_latent, train_wave = targets(vae, train, device)
    val_latent, val_wave = targets(vae, val, device)
    train_common = train_wave.mean(0).to(device)

    eval_positions = torch.linspace(0, len(val.image_indices) - 1, 200).round().long().tolist()
    pool = [i for i in range(len(val.image_indices)) if i not in set(eval_positions)]
    select_positions = [pool[i] for i in torch.linspace(0, len(pool) - 1, 256).round().long().tolist()]
    if set(select_positions) & set(eval_positions):
        raise ValueError("Val selection and Val200 reporting overlap")
    train_ds = Pairs(token_file, cache["shape"], range(len(train.image_indices)), train_latent, train_wave)
    select_ds = Pairs(token_file, cache["shape"],
                      [len(train.image_indices) + i for i in select_positions],
                      val_latent[select_positions], val_wave[select_positions])
    eval_ds = Pairs(token_file, cache["shape"],
                    [len(train.image_indices) + i for i in eval_positions],
                    val_latent[eval_positions], val_wave[eval_positions])
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed),
                              pin_memory=device.type == "cuda")
    select_loader = DataLoader(select_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    mapper = ImageToEEGMeanLatent(**ck["model_config"]).to(device)
    mapper.load_state_dict(ck["state_dict"])
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=1e-5)
    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    initial_hash = checksum(args.initial_mapper)
    config = {"loss": args.loss, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
              "wave_weight": args.wave_weight, "corr_weight": args.corr_weight,
              "specific_weight": args.specific_weight,
              "specific_common": "E04 Train four-trial stimulus means only",
              "seed": args.seed, "initial_mapper_sha256": initial_hash,
              "vae_sha256": checksum(args.vae_checkpoint), "vit_sha256": cache["vit_sha256"],
              "cache_manifest": str(args.cache_manifest.resolve()),
              "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
              "checkpoint_selection": "minimum waveform MSE on fixed 256 Val images disjoint from reported Val200",
              "reported_val200_positions": eval_positions, "val_selection_positions": select_positions,
              "target": "per-image four-real-trial EEG mean and four-real-trial VAE mu mean",
              "test_accessed": False}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best_mse = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        mapper.train()
        sums = {"latent": 0.0, "wave": 0.0, "corr": 0.0, "specific": 0.0}
        seen = 0
        for tokens, target_latent, target_wave in train_loader:
            tokens = tokens.to(device, non_blocking=True)
            target_latent = target_latent.to(device, non_blocking=True)
            target_wave = target_wave.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predicted_latent = mapper(tokens)
                predicted_wave = vae.decode(predicted_latent)[:, 0] if args.loss != "L1" else None
            latent_loss = F.mse_loss(predicted_latent.float(), target_latent)
            wave_loss = (F.mse_loss(predicted_wave.float(), target_wave)
                         if predicted_wave is not None else latent_loss.new_zeros(()))
            correlation_loss = (corr_loss(predicted_wave, target_wave)
                                if args.loss in ("L3", "L4") else latent_loss.new_zeros(()))
            specific_loss = (corr_loss(predicted_wave.float() - train_common,
                                       target_wave - train_common)
                             if args.loss == "L4" else latent_loss.new_zeros(()))
            loss = latent_loss
            if args.loss in ("L2", "L3", "L4"):
                loss = loss + args.wave_weight * wave_loss
            if args.loss in ("L3", "L4"):
                loss = loss + args.corr_weight * correlation_loss
            if args.loss == "L4":
                loss = loss + args.specific_weight * specific_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite Mapper loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite Mapper gradient")
            optimizer.step()
            for key, value in (("latent", latent_loss), ("wave", wave_loss),
                               ("corr", correlation_loss), ("specific", specific_loss)):
                sums[key] += float(value.detach()) * len(tokens)
            seen += len(tokens)
        selected = validate(mapper, vae, select_loader, device)
        row = {"epoch": epoch, "train_latent_mse": sums["latent"] / seen,
               "train_wave_mse": sums["wave"] / seen, "train_corr_loss": sums["corr"] / seen,
               "train_specific_loss": sums["specific"] / seen,
               "selection_val_wave_mse": selected["mse"],
               "selection_val_pearson": selected["pearson"],
               "seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        if selected["mse"] < best_mse:
            best_mse = selected["mse"]
            torch.save({"state_dict": mapper.state_dict(), "model_config": ck["model_config"],
                        "subject": "sub-08", "vae_sha256": config["vae_sha256"],
                        "vit_sha256": cache["vit_sha256"], "split_sha256": EXPECTED_SPLIT_SHA,
                        "representation": LABEL, "loss_arm": args.loss,
                        "epoch": epoch, "selection_val_wave_mse": best_mse},
                       output / "checkpoints/mapper_best.pt")

    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_ck = torch.load(output / "checkpoints/mapper_best.pt", map_location="cpu", weights_only=False)
    mapper.load_state_dict(best_ck["state_dict"])
    report_ids = [val.image_indices[i] for i in eval_positions]
    mismatch = fixed_image_mismatch(report_ids, args.seed)
    report = evaluate(mapper, vae, eval_loader, device, report_ids, mismatch)
    summary = {"status": "M3.2.2_sub08_Val200_exploratory_loss_ablation",
               "arm": args.loss, "best_epoch": best_ck["epoch"], "epochs_run": args.epochs,
               "selection_val_wave_mse": best_mse, "Val200": report,
               "correct_minus_wrong_mse": report["correct"]["mse"] - report["wrong"]["mse"],
               "checkpoint_sha256": checksum(output / "checkpoints/mapper_best.pt"),
               "test_accessed": False,
               "limitations": ["Historical upstream MVNN was not Train-only isolated",
                               "Val200 has been viewed in prior M1/M3 exploratory work"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "arm": args.loss,
                      "best_epoch": best_ck["epoch"], "Val200_mse": report["correct"]["mse"],
                      "Val200_pearson": report["correct"]["pearson"],
                      "Val200_specific_r": report["correct"]["specific_pearson"]}))


if __name__ == "__main__":
    main()
