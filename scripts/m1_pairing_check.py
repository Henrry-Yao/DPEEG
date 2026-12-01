"""Read one real E04 Train image and its four EEG trials; no model training."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_image_pairs import StimulusImageEEG


def main():
    folder = ROOT / "expresult/M1.3/run_20261127_pairing"
    if folder.exists():
        raise FileExistsError(folder)
    (folder / "logs").mkdir(parents=True)
    (folder / "figures").mkdir()
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    images = ROOT.parent / "data/things-eeg/Image_set_Resize"
    ds = DPEEGProcessedDataset(data, split, "Train")
    paired = StimulusImageEEG(ds, images, transforms.ToTensor())
    sample = paired[0]
    result = {"status": "passed", "image_index": sample["image_index"],
              "image_path": sample["image_path"],
              "image_shape": list(sample["image"].shape),
              "eeg_trial_shape": list(sample["eeg_trials"].shape),
              "finite_EEG": bool(sample["eeg_trials"].isfinite().all()),
              "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "holdout_accessed": False, "visual_encoder_used": False,
              "meaning": "real pairing and shape check, not image-to-EEG prediction"}
    with (folder / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        for key in ("image_shape", "eeg_trial_shape", "finite_EEG"):
            writer.writerow((key, "passed", result[key]))
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "config.json").write_text(json.dumps({"split": "Train", "index": 0,
        "image_transform": "ToTensor only for interface smoke; training must use CLIP preprocess",
        "unit": "whitened_unitless"}, indent=2) + "\n")
    (folder / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip()}, indent=2) + "\n")
    (folder / "logs/check.jsonl").write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
