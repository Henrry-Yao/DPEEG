"""Matched sub-08 A/B anchored-Decoder Mapper experiments on E04 Train/Val.

A: D(zbar + g); B: Xbar + D(zbar + g) - D(zbar), with
g = frozen-architecture Mapper(image) - zbar. All anchors come from Train.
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_metrics import fixed_image_mismatch, image_specific_scores, score_rows
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from scripts.m1_train_mapper_cached import checksum
from scripts.m3_train_mapper_wave import Pairs, corr_loss, targets

VAE = ROOT / "expresult/M1.2/run_20261127_continue_beta01/checkpoints/V2_best.pt"
MAPPER = ROOT / "expresult/M1.3/run_20261127_vit_mapper_cached/checkpoints/mapper_best.pt"
CACHE = ROOT / "expresult/M3.2/vit_cache/cache_manifest.json"
ANCHORS = ROOT / "expresult/M3.2/anchor_B_precheck/anchors.pt"


def anchored_wave(decoded, mode, xbar, decoder_anchor):
    if mode == "A":
        return decoded
    return xbar + (decoded - decoder_anchor)


@torch.no_grad()
def predict(model, vae, tokens, device, mode, zbar, xbar, decoder_anchor, batch=32):
    model.eval()
    predictions, latents = [], []
    for chunk in tokens.split(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mapper_latent = model(chunk.to(device)).float()
        latent = zbar + (mapper_latent - zbar)
        decoded = vae.decode(latent)[:, 0].float()
        predictions.append(anchored_wave(decoded, mode, xbar, decoder_anchor).cpu())
        latents.append(latent.cpu())
    return torch.cat(predictions), torch.cat(latents)


@torch.no_grad()
def validate(model, vae, loader, device, mode, zbar, xbar, decoder_anchor):
    model.eval()
    squared = count = 0.0
    for tokens, _, target in loader:
        tokens = tokens.to(device)
        target = target.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mapper_latent = model(tokens).float()
        latent = zbar + (mapper_latent - zbar)
        decoded = vae.decode(latent)[:, 0].float()
        wave = anchored_wave(decoded, mode, xbar, decoder_anchor)
        squared += F.mse_loss(wave, target, reduction="sum").item()
        count += len(tokens)
    return squared / (count * 63 * 250)


def score(pred, truth, ids):
    rows, anomalies = score_rows(pred, truth, prediction_ids=ids, truth_ids=ids,
                                 unit="whitened_unitless")
    return {**{key: float(value.double().mean()) for key, value in rows.items()},
            **image_specific_scores(pred, truth, ids), "anomalies": anomalies}


@torch.no_grad()
def linearization(vae, predicted_latent, zbar, decoder_anchor, device):
    positions = torch.linspace(0, len(predicted_latent) - 1, 20).round().long().tolist()
    g = predicted_latent[positions].to(device) - zbar
    anchor = zbar.expand_as(g)
    h = 0.01
    plus = vae.decode(anchor + g)[:, 0].float()
    tangent = (vae.decode(anchor + h * g)[:, 0].float() -
               vae.decode(anchor - h * g)[:, 0].float()) / (2 * h)
    delta = plus - decoder_anchor
    nonlinear = delta - tangent
    return {"images": len(g), "finite_difference_h": h,
            "g_rms": float(g.square().mean().sqrt()),
            "zbar_rms": float(zbar.square().mean().sqrt()),
            "decoded_delta_rms": float(delta.square().mean().sqrt()),
            "nonlinear_remainder_rms": float(nonlinear.square().mean().sqrt()),
            "nonlinear_to_delta_rms": float(nonlinear.square().mean().sqrt() /
                                            delta.square().mean().sqrt().clamp_min(1e-8))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("A", "B"), required=True)
    parser.add_argument("--loss", choices=("L3", "L4"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wave-weight", type=float, default=1.0)
    parser.add_argument("--corr-weight", type=float, default=0.1)
    parser.add_argument("--specific-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.mode == "A" and args.loss != "L3":
        raise ValueError("predeclared arms are A-L3, B-L3, B-L4")
    if (args.epochs < 1 or args.batch < 1 or args.lr <= 0 or args.wave_weight < 0
            or args.corr_weight < 0 or args.specific_weight < 0):
        raise ValueError("invalid fixed training budget")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.perf_counter()
    cache = json.loads(CACHE.read_text())
    if (cache["shape"] != [14059, 257, 768] or cache["train_count"] != 11578
            or cache["val_count"] != 2481 or cache["split_sha256"] != EXPECTED_SPLIT_SHA
            or cache["holdout_included"]):
        raise ValueError("visual cache protocol mismatch")
    token_file = Path(cache["token_file"])
    if token_file.stat().st_size != 14059 * 257 * 768 * 2:
        raise ValueError("visual cache incomplete")
    original = torch.load(MAPPER, map_location="cpu", weights_only=False)
    if (original.get("subject", "sub-08") != "sub-08" or original["vae_sha256"] != checksum(VAE)
            or original["vit_sha256"] != cache["vit_sha256"]
            or original["split_sha256"] != EXPECTED_SPLIT_SHA
            or original["representation"] != LABEL):
        raise ValueError("original Mapper provenance mismatch")
    anchor_ck = torch.load(ANCHORS, map_location="cpu", weights_only=False)
    if (anchor_ck["subject"] != "sub-08" or anchor_ck["vae_sha256"] != checksum(VAE)
            or anchor_ck["split_sha256"] != EXPECTED_SPLIT_SHA
            or anchor_ck["representation"] != LABEL
            or anchor_ck["train_stimuli"] != 11578
            or anchor_ck["real_trials_per_train_stimulus"] != 4):
        raise ValueError("Train anchor provenance mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    if cache["image_indices"] != train.image_indices + val.image_indices:
        raise ValueError("visual cache image pairing mismatch")
    vae, vae_ck = load_m1_vae(VAE, train.channel_names, device)
    if vae_ck.get("subject", "sub-08") != "sub-08":
        raise ValueError("VAE subject mismatch")
    zbar = anchor_ck["zbar"].to(device).float()
    xbar = anchor_ck["xbar"].to(device).float()
    cached_decoder_anchor = anchor_ck["decoder_zbar"].to(device).float()
    with torch.no_grad():
        decoder_anchor = vae.decode(zbar)[:, 0].float()
        if not torch.allclose(decoder_anchor, cached_decoder_anchor[None], atol=1e-6, rtol=1e-6):
            raise ValueError("cached Decoder anchor differs from current VAE")
    if not torch.equal(anchored_wave(decoder_anchor, "B", xbar, decoder_anchor), xbar[None]):
        raise AssertionError("B(g=0) must equal Train-mean waveform exactly")
    train_latent, train_wave = targets(vae, train, device)
    val_latent, val_wave = targets(vae, val, device)
    eval_positions = torch.linspace(0, len(val.image_indices) - 1, 200).round().long().tolist()
    eval_set = set(eval_positions)
    pool = [i for i in range(len(val.image_indices)) if i not in eval_set]
    select_positions = [pool[i] for i in torch.linspace(0, len(pool) - 1, 256).round().long().tolist()]
    if eval_set & set(select_positions):
        raise ValueError("selection and reporting Val subsets overlap")
    train_ds = Pairs(token_file, cache["shape"], range(11578), train_latent, train_wave)
    select_ds = Pairs(token_file, cache["shape"], [11578 + i for i in select_positions],
                      val_latent[select_positions], val_wave[select_positions])
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed),
                              pin_memory=device.type == "cuda")
    select_loader = DataLoader(select_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    model = ImageToEEGMeanLatent(**original["model_config"]).to(device)
    model.load_state_dict(original["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    output.mkdir(parents=True)
    (output / "checkpoints").mkdir()
    config = {"subject": "sub-08", "mode": args.mode, "loss": args.loss,
              "formula_A": "D(zbar + g)", "formula_B": "Xbar + D(zbar + g) - D(zbar)",
              "g": "Mapper(image) - zbar", "g_zero_exact_equal_Xbar": True,
              "initial_mapper_sha256": checksum(MAPPER), "vae_sha256": checksum(VAE),
              "anchor_sha256": checksum(ANCHORS), "vit_sha256": cache["vit_sha256"],
              "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
              "wave_weight": args.wave_weight, "corr_weight": args.corr_weight,
              "specific_weight": args.specific_weight, "seed": args.seed,
              "selection": "minimum waveform MSE on fixed 256 Val images disjoint from Val200",
              "reported_val200_positions": eval_positions,
              "selection_positions": select_positions,
              "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
              "test_accessed": False}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"latent": 0.0, "wave": 0.0, "corr": 0.0, "specific": 0.0}
        seen = 0
        for tokens, target_latent, target_wave in train_loader:
            tokens = tokens.to(device, non_blocking=True)
            target_latent = target_latent.to(device, non_blocking=True)
            target_wave = target_wave.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predicted_latent = model(tokens).float()
            decoded = vae.decode(zbar + (predicted_latent - zbar))[:, 0].float()
            predicted_wave = anchored_wave(decoded, args.mode, xbar, decoder_anchor)
            latent_loss = F.mse_loss(predicted_latent, target_latent)
            waveform_loss = F.mse_loss(predicted_wave, target_wave)
            correlation_loss = corr_loss(predicted_wave, target_wave)
            specific_loss = (corr_loss(predicted_wave - xbar, target_wave - xbar)
                             if args.loss == "L4" else latent_loss.new_zeros(()))
            loss = latent_loss + args.wave_weight * waveform_loss + args.corr_weight * correlation_loss
            if args.loss == "L4":
                loss = loss + args.specific_weight * specific_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite anchored Mapper loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite Mapper gradient")
            optimizer.step()
            for key, value in (("latent", latent_loss), ("wave", waveform_loss),
                               ("corr", correlation_loss), ("specific", specific_loss)):
                sums[key] += float(value.detach()) * len(tokens)
            seen += len(tokens)
        selected = validate(model, vae, select_loader, device, args.mode, zbar, xbar, decoder_anchor)
        row = {"epoch": epoch, **{f"train_{key}": total / seen for key, total in sums.items()},
               "selection_val_wave_mse": selected,
               "seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        if selected < best:
            best = selected
            torch.save({"state_dict": model.state_dict(), "model_config": original["model_config"],
                        "subject": "sub-08", "mode": args.mode, "loss_arm": args.loss,
                        "vae_sha256": config["vae_sha256"], "vit_sha256": cache["vit_sha256"],
                        "anchor_sha256": config["anchor_sha256"],
                        "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
                        "epoch": epoch, "selection_val_wave_mse": best},
                       output / "checkpoints/mapper_best.pt")

    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_ck = torch.load(output / "checkpoints/mapper_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["state_dict"])
    ids = [val.image_indices[i] for i in eval_positions]
    token_map = np.memmap(token_file, mode="r", dtype="float16", shape=tuple(cache["shape"]))
    val_tokens = torch.from_numpy(np.array(token_map[np.asarray(eval_positions) + 11578], copy=True))
    prediction, predicted_latent = predict(model, vae, val_tokens, device, args.mode,
                                           zbar, xbar, decoder_anchor)
    truth = val_wave[eval_positions]
    order = fixed_image_mismatch(ids, args.seed)
    results = {"correct": score(prediction, truth, ids),
               "wrong": score(prediction[order], truth, ids)}
    np.savez_compressed(output / "val200_predictions.npz", pred=prediction.numpy(),
                        latent=predicted_latent.numpy(), image_indices=np.asarray(ids))
    remainder = linearization(vae, predicted_latent, zbar, decoder_anchor, device)
    summary = {"status": "M3_anchored_mapper_Val200_exploratory",
               "arm": f"{args.mode}_{args.loss}", "best_epoch": best_ck["epoch"],
               "epochs_run": args.epochs, "selection_val_wave_mse": best,
               "Val200": results, "linearization_20": remainder,
               "checkpoint_sha256": checksum(output / "checkpoints/mapper_best.pt"),
               "test_accessed": False,
               "limitations": ["M1 initial Mapper checkpoint was selected on full E04 Val including Val200",
                               "Historical upstream MVNN was not Train-only isolated",
                               "Val200 is repeatedly viewed; descriptive intervals are not independent confirmation"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "arm": summary["arm"],
                      "best_epoch": best_ck["epoch"],
                      "Val200_mse": results["correct"]["mse"],
                      "Val200_pearson": results["correct"]["pearson"],
                      "Val200_specific_r": results["correct"]["specific_pearson"],
                      "nonlinear_ratio": remainder["nonlinear_to_delta_rms"]}))


if __name__ == "__main__":
    main()
