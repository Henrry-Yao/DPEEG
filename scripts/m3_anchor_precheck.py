"""Train-only latent/waveform anchors and a Val200 Decoder-bias precheck."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_metrics import score_rows
from eeg_pipeline.m1_vae_interface import load_m1_vae
from scripts.m1_train_mapper_cached import checksum

VAE = ROOT / "expresult/M1.2/run_20261127_continue_beta01/checkpoints/V2_best.pt"


def metrics(pred, truth, ids):
    rows, anomalies = score_rows(pred, truth, prediction_ids=ids, truth_ids=ids,
                                 unit="whitened_unitless")
    return {**{key: float(value.double().mean()) for key, value in rows.items()},
            "anomalies": anomalies}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, default=VAE)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.batch < 1:
        raise ValueError("batch must be positive")

    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, vae_ck = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    if (vae_ck.get("subject", "sub-08") != "sub-08" or
            vae_ck["split_sha256"] != EXPECTED_SPLIT_SHA or
            vae_ck["representation"] != LABEL):
        raise ValueError("VAE provenance mismatch")
    latent_sum = torch.zeros(4, 16, 63, dtype=torch.float64)
    waveform_sum = torch.zeros(63, 250, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(train.image_indices), args.batch):
            ids = train.image_indices[start:start + args.batch]
            eeg = torch.as_tensor(train.eeg[ids], dtype=torch.float32, device=device)
            latent, _ = vae.encode(eeg.reshape(-1, 1, 63, 250))
            latent_sum += latent.reshape(len(ids), 4, 4, 16, 63).mean(1).double().sum(0).cpu()
            waveform_sum += eeg.mean(1).double().sum(0).cpu()
        n_train = len(train.image_indices)
        zbar = (latent_sum / n_train).float().unsqueeze(0)
        xbar = (waveform_sum / n_train).float()
        decoder_anchor = vae.decode(zbar.to(device))[0, 0].float().cpu()
    if zbar.shape != (1, 4, 16, 63) or xbar.shape != (63, 250):
        raise ValueError("anchor shape mismatch")
    # Parentheses matter for the exact finite-precision identity at g=0.
    b_zero = xbar + (decoder_anchor - decoder_anchor)
    if not torch.equal(b_zero, xbar):
        raise AssertionError("B(g=0) must exactly equal Train-mean waveform")

    positions = torch.linspace(0, len(val.image_indices) - 1, 200).round().long().tolist()
    ids = [val.image_indices[p] for p in positions]
    truth = torch.as_tensor(val.eeg[ids], dtype=torch.float32).mean(1)
    a_zero = decoder_anchor.expand_as(truth)
    b_zero_batch = b_zero.expand_as(truth)
    results = {"A_g0_decoder_anchor": metrics(a_zero, truth, ids),
               "B_g0_train_mean": metrics(b_zero_batch, truth, ids),
               "Train_mean": metrics(xbar.expand_as(truth), truth, ids)}
    for name in results["Train_mean"]:
        if name != "anomalies" and results["B_g0_train_mean"][name] != results["Train_mean"][name]:
            raise AssertionError(f"B(g=0) score differs from Train-mean: {name}")

    output.mkdir(parents=True)
    anchor_path = output / "anchors.pt"
    torch.save({"zbar": zbar, "xbar": xbar, "decoder_zbar": decoder_anchor,
                "vae_sha256": checksum(args.vae_checkpoint),
                "split_sha256": EXPECTED_SPLIT_SHA, "representation": LABEL,
                "subject": "sub-08", "train_stimuli": n_train,
                "real_trials_per_train_stimulus": 4}, anchor_path)
    with (output / "results.csv").open("w", newline="") as stream:
        fields = ("arm", "mse", "pearson", "cosine", "psd_log10_mae_2_30",
                  "amplitude_ratio")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm, values in results.items():
            writer.writerow({"arm": arm, **{key: values[key] for key in fields[1:]}})
    summary = {"status": "M3_anchored_B_train_only_precheck_Val200",
               "subject": "sub-08", "train_stimuli": n_train,
               "real_trials_per_train_stimulus": 4,
               "val_stimuli": len(ids), "val_real_repeats": 4,
               "zbar_definition": "Train stimulus mean of four frozen VAE mu latents, then mean across all Train stimuli",
               "xbar_definition": "Train stimulus mean of four real EEG trials, then mean across all Train stimuli",
               "g_zero_exact_equal_train_mean": True,
               "decoder_anchor_vs_train_mean_mse": float((decoder_anchor - xbar).square().mean()),
               "decoder_anchor_vs_train_mean_rms": float((decoder_anchor - xbar).square().mean().sqrt()),
               "vae_sha256": checksum(args.vae_checkpoint),
               "anchors_sha256": checksum(anchor_path),
               "test_accessed": False,
               "results": results,
               "limitations": ["Historical upstream MVNN was not Train-only isolated",
                               "Val200 has been viewed in prior M1/M3 exploratory work"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"],
                      "D_zbar_mse": results["A_g0_decoder_anchor"]["mse"],
                      "D_zbar_pearson": results["A_g0_decoder_anchor"]["pearson"],
                      "Train_mean_mse": results["Train_mean"]["mse"],
                      "Train_mean_pearson": results["Train_mean"]["pearson"],
                      "anchor_bias_mse": summary["decoder_anchor_vs_train_mean_mse"]}))


if __name__ == "__main__":
    main()
