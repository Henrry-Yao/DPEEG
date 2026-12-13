"""Exploratory official Test80 recheck of frozen deterministic sub-08 B-L4."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.m1_metrics import (fixed_image_mismatch, image_specific_scores,
                                     score_rows, score_synchronization_likelihood)
from scripts.m3_b_l4_generate import generate


def top5(pred, truth):
    p = pred - pred.mean(0)
    y = truth - truth.mean(0)
    p, y = p.flatten(1), y.flatten(1)
    p = torch.nn.functional.normalize(p - p.mean(1, keepdim=True), dim=1)
    y = torch.nn.functional.normalize(y - y.mean(1, keepdim=True), dim=1)
    scores = p @ y.T
    return float((scores.topk(5, dim=1).indices ==
                  torch.arange(len(scores))[:, None]).any(1).float().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "configs/eeg/m3_b_l4_candidate.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    data = torch.load(ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/test.pt",
                      map_location="cpu", weights_only=False)
    eeg = np.asarray(data["eeg"])
    images = np.asarray(data["img"])
    if eeg.shape != (200, 80, 63, 250) or images.shape != (200, 80):
        raise ValueError("official Test80 shape mismatch")
    if any(len(set(row)) != 1 for row in images):
        raise ValueError("Test80 image path mismatch")
    paths = [str(row[0]) for row in images]
    truth = torch.as_tensor(eeg, dtype=torch.float32).mean(1)
    channels = list(data["ch_names"])
    del data, eeg, images
    prediction, model_channels = generate(paths,
        ROOT.parent / "data/things-eeg/Image_set_Resize", args.manifest)
    if model_channels != channels or prediction.shape != truth.shape:
        raise ValueError("prediction/Test channel mismatch")
    ids = list(range(200))
    rows, flags = score_rows(prediction, truth, prediction_ids=ids, truth_ids=ids,
                             unit="whitened_unitless")
    wrong_order = fixed_image_mismatch(ids, 20261208)
    wrong, _ = score_rows(prediction[wrong_order], truth, prediction_ids=ids,
                          truth_ids=ids, unit="whitened_unitless")
    metrics = {key: float(value.double().mean()) for key, value in rows.items()}
    metrics.update(image_specific_scores(prediction, truth, ids))
    metrics["specific_top5"] = top5(prediction, truth)
    sl_positions = np.linspace(0, 199, 20).round().astype(int)
    metrics["sl_20"] = float(score_synchronization_likelihood(
        prediction[sl_positions].numpy(), truth[sl_positions].numpy()).mean())
    metrics["wrong_minus_correct_mse"] = float((wrong["mse"] - rows["mse"]).double().mean())
    metrics["anomalies"] = flags
    record = json.loads(args.manifest.read_text())
    if abs(metrics["mse"] - record["official_test80_exploratory"]["mse"]) > 5e-5:
        raise ValueError("frozen B-L4 Test80 score changed unexpectedly")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "exploratory_previously_viewed_official_Test80",
                                  "subject": "sub-08", "images": 200,
                                  "real_repeats_per_image": 80,
                                  "generated_draws": 0,
                                  "prediction": "deterministic_M3_B_L4_mean",
                                  "test_used_for_training_or_selection": False,
                                  "upstream_train_only_MVNN": False,
                                  "metrics": metrics}, indent=2) + "\n")
    print(json.dumps({"output": str(output), "mse": metrics["mse"],
                      "pearson": metrics["pearson"], "cosine": metrics["cosine"]}))


if __name__ == "__main__":
    main()
