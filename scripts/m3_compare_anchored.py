"""Paired, descriptive E04 Val200 comparison of matched anchored Mapper arms."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset
from eeg_pipeline.m1_metrics import fixed_image_mismatch, image_specific_scores, score_rows

BASE = ROOT / "expresult/M3.2"
ARMS = ("anchor_A_L3", "anchor_B_L3", "anchor_B_L4")
SEED = 20261208


def interval(values, draws):
    return [float(v) for v in np.quantile(values[draws].mean(1), (0.025, 0.975))]


def main():
    output = BASE / "anchor_B_comparison"
    summaries = {arm: json.loads((BASE / arm / "summary.json").read_text()) for arm in ARMS}
    configs = {arm: json.loads((BASE / arm / "config.json").read_text()) for arm in ARMS}
    for key in ("seed", "epochs", "batch", "lr", "initial_mapper_sha256", "vae_sha256",
                "anchor_sha256", "vit_sha256", "selection_positions", "reported_val200_positions"):
        if len({json.dumps(configs[arm][key]) for arm in ARMS}) != 1:
            raise ValueError(f"arm protocol mismatch: {key}")
    if any(summaries[arm]["test_accessed"] for arm in ARMS):
        raise ValueError("official Test not permitted")
    arrays = {arm: np.load(BASE / arm / "val200_predictions.npz") for arm in ARMS}
    ids = arrays[ARMS[0]]["image_indices"].tolist()
    if any(arrays[arm]["image_indices"].tolist() != ids for arm in ARMS):
        raise ValueError("Val200 image pairing mismatch")
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    val = DPEEGProcessedDataset(data, split, "Val", loaded_data=train.loaded_data)
    positions = configs[ARMS[0]]["reported_val200_positions"]
    if ids != [val.image_indices[i] for i in positions]:
        raise ValueError("Val200 does not match frozen manifest")
    truth = torch.as_tensor(val.eeg[ids], dtype=torch.float32).mean(1)
    order = fixed_image_mismatch(ids, SEED)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ids), size=(2000, len(ids)))
    records, mse_rows = {}, {}
    for arm in ARMS:
        pred = torch.from_numpy(arrays[arm]["pred"])
        if pred.shape != truth.shape:
            raise ValueError(f"shape mismatch: {arm}")
        correct, _ = score_rows(pred, truth, prediction_ids=ids, truth_ids=ids,
                                unit="whitened_unitless")
        wrong, _ = score_rows(pred[order], truth, prediction_ids=ids, truth_ids=ids,
                              unit="whitened_unitless")
        mse_rows[arm] = correct["mse"].numpy()
        mismatch = (wrong["mse"] - correct["mse"]).numpy()
        wrong_corr = (correct["pearson"] - wrong["pearson"]).numpy()
        metrics = {key: float(values.double().mean()) for key, values in correct.items()}
        metrics.update(image_specific_scores(pred, truth, ids))
        records[arm] = {"correct": metrics,
                        "wrong_minus_correct_mse": float(mismatch.mean()),
                        "wrong_minus_correct_mse_ci95": interval(mismatch, draws),
                        "correct_minus_wrong_pearson": float(wrong_corr.mean()),
                        "correct_minus_wrong_pearson_ci95": interval(wrong_corr, draws),
                        "best_epoch": summaries[arm]["best_epoch"],
                        "linearization_20": summaries[arm]["linearization_20"]}
    comparisons = {}
    for left, right in (("anchor_A_L3", "anchor_B_L3"),
                        ("anchor_A_L3", "anchor_B_L4"),
                        ("anchor_B_L3", "anchor_B_L4")):
        improvement = mse_rows[left] - mse_rows[right]
        comparisons[f"{right}_vs_{left}"] = {"mse_improvement": float(improvement.mean()),
                                              "mse_improvement_ci95": interval(improvement, draws)}
    precheck = json.loads((BASE / "anchor_B_precheck/summary.json").read_text())
    if not precheck["g_zero_exact_equal_train_mean"]:
        raise ValueError("B zero identity not verified")
    anchor = torch.load(BASE / "anchor_B_precheck/anchors.pt", map_location="cpu", weights_only=False)
    baseline = anchor["xbar"].expand_as(truth)
    baseline_rows, _ = score_rows(baseline, truth, prediction_ids=ids, truth_ids=ids,
                                   unit="whitened_unitless")
    if abs(float(baseline_rows["mse"].double().mean()) - precheck["results"]["Train_mean"]["mse"]) > 1e-8:
        raise ValueError("Train-mean baseline protocol mismatch")
    baseline_mse = baseline_rows["mse"].numpy()
    for arm in ARMS:
        improvement = baseline_mse - mse_rows[arm]
        records[arm]["g0_minus_arm_mse"] = float(improvement.mean())
        records[arm]["g0_minus_arm_mse_ci95"] = interval(improvement, draws)
    output.mkdir(parents=True, exist_ok=True)
    fields = ("arm", "mse", "pearson", "cosine", "specific_pearson", "specific_top1",
              "wrong_minus_correct_mse", "correct_minus_wrong_pearson", "g_rms",
              "nonlinear_to_delta_rms")
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            row = records[arm]
            writer.writerow({"arm": arm, **{key: row["correct"][key] for key in fields[1:6]},
                             "wrong_minus_correct_mse": row["wrong_minus_correct_mse"],
                             "correct_minus_wrong_pearson": row["correct_minus_wrong_pearson"],
                             "g_rms": row["linearization_20"]["g_rms"],
                             "nonlinear_to_delta_rms": row["linearization_20"]["nonlinear_to_delta_rms"]})
    summary = {"status": "M3_anchored_A_B_Val200_exploratory",
               "subject": "sub-08", "split": "E04 Val", "stimuli": len(ids),
               "real_target_repeats": 4, "test_accessed": False,
               "bootstrap": "2000 paired stimulus resamples; descriptive on repeatedly viewed Val200",
               "B_g0_exact_train_mean": True,
               "precheck": {key: precheck["results"][key] for key in
                            ("A_g0_decoder_anchor", "B_g0_train_mean")},
               "arms": records, "comparisons": comparisons,
               "limitations": ["Initial M1 Mapper selected on full E04 Val including Val200",
                               "Historical MVNN whitening was not Train-only isolated",
                               "Val200 intervals are exploratory, not independent confirmation"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), "comparisons": comparisons}))


if __name__ == "__main__":
    main()
