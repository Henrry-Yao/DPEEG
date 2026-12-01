"""Render one archived M1.6 test stimulus as a 63-channel comparison."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.m1_visualize import plot_real_first_mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True,
                        help="M1.6 example_first_stimulus.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.sample, allow_pickle=False) as sample:
        if str(sample["unit"]) != "whitened_unitless" or int(sample["draws"]) != 80:
            raise ValueError("expected a whitened M1.6 80-draw sample")
        image = str(sample["image_path"])
        if not image.startswith("test_images/"):
            raise ValueError("expected an official-test image path")
        channels = list(map(str, sample["channel_names"]))
        result = plot_real_first_mean(
            sample["truth_mean"], sample["first_generated"],
            sample["generated_mean"], channels, sample["times_seconds"],
            args.output,
            title="Official test: real 80-trial mean | M1 first draw | M1 80-draw mean (whitened)",
        )
    print(json.dumps({**result, "image_path": image, "real_trials": 80,
                      "generated_draws": 80, "source": str(args.sample.resolve())}))


if __name__ == "__main__":
    main()
