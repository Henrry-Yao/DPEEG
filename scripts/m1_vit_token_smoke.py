"""Check the OpenCLIP ViT-L/14 257x768 token path with random weights."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import open_clip
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens


def main():
    out = ROOT / "expresult/M1.3/run_20261127_vit_shape"
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    torch.manual_seed(20261127)
    torch.set_num_threads(4)
    model = open_clip.create_model("ViT-L-14", pretrained=None).eval()
    visual = FrozenViTL14Tokens.__new__(FrozenViTL14Tokens)
    visual.model = model
    visual.device = torch.device("cpu")
    pixels = torch.randn(1, 3, 224, 224)
    tokens = visual(pixels)
    pooled = model.visual(pixels)
    delta = float((tokens[:, 0] - pooled).abs().max())
    assert tokens.shape == (1, 257, 768) and delta < 1e-4
    result = {"status": "passed", "token_shape": list(tokens.shape),
              "max_cls_projection_difference": delta,
              "weights": "random_untrained", "pixels": "synthetic_random",
              "scientific_inference": "none"}
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        writer.writerow(("token_shape", "passed", str(result["token_shape"])))
        writer.writerow(("cls_projection_max_difference", "passed", delta))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({"model": "ViT-L-14",
        "pretrained": None, "seed": 20261127}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "open_clip": open_clip.__version__, "torch": torch.__version__,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip()}, indent=2) + "\n")
    (out / "logs/check.jsonl").write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
