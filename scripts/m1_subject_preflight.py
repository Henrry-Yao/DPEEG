"""Check an M1 subject's Train/Val data without opening the official test set."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/eeg/dpeeg_v4_m1_candidate.json").read_text())
    if manifest["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise ValueError("M1 split manifest mismatch")
    source = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten" / args.subject / "train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(source, split, "Train")
    val = DPEEGProcessedDataset(source, split, "Val", loaded_data=train.loaded_data)
    reference = torch.load(ROOT / manifest["vae"]["path"], map_location="cpu", weights_only=False)
    if len(train.image_indices) != 11578 or len(val.image_indices) != 2481:
        raise ValueError("unexpected Train/Val stimulus counts")
    if set(train.image_indices) & set(val.image_indices):
        raise ValueError("stimulus overlap between Train and Val")
    if train.eeg.shape[1:] != (4, 63, 250) or train.images.shape[1:] != (4,):
        raise ValueError("unexpected EEG or repeated-image shape")
    if train.channel_names != reference["channel_names"] or not np.allclose(train.times, np.arange(250) / 250):
        raise ValueError("channel order or time axis differs from frozen M1")
    result = {"subject": args.subject, "status": "train_val_compatible",
              "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "train_stimuli": len(train.image_indices), "val_stimuli": len(val.image_indices),
              "trials_per_stimulus": 4, "eeg_shape": [63, 250],
              "channel_order_matches_sub08_m1": True, "official_test_accessed": False,
              "training_status": "not_started"}
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
