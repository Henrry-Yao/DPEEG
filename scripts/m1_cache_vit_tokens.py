"""One temporary FP16 ViT-L/14 token cache for E04 Train+Val only.

This exists solely to avoid recomputing frozen ViT tokens every mapper epoch.
No EEG arrays or Holdout images are copied. Remove tokens.f16 after training.
"""
import csv
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import EXPECTED_SPLIT_SHA
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens


class Images(Dataset):
    def __init__(self, root, paths, preprocess):
        self.root = Path(root).resolve()
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = (self.root / self.paths[index]).resolve()
        path.relative_to(self.root)
        with Image.open(path) as file:
            return self.preprocess(file.convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "expresult/M1.3/run_20261127_vit_cache")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    split = ROOT / "expresult/E04/split_manifest.csv"
    if hashlib.sha256(split.read_bytes()).hexdigest() != EXPECTED_SPLIT_SHA:
        raise ValueError("E04 split manifest changed")
    with split.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    train = [row for row in rows if row["split"] == "Train"]
    val = [row for row in rows if row["split"] == "Val"]
    if len(train) != 11578 or len(val) != 2481:
        raise ValueError("unexpected E04 Train/Val sizes")
    selected = train + val
    paths = [row["stimulus_image_path"] for row in selected]
    ids = [int(row["image_index"]) for row in selected]
    if len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
        raise ValueError("image stimulus duplicates")
    pretrained = ROOT / "expresult/M1.3/pretrained/ViT-L-14.pt"
    source = json.loads((pretrained.parent / "source.json").read_text())
    if source.get("checkpoint") != str(pretrained) or not source.get("verified"):
        raise ValueError("visual checkpoint provenance missing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    visual = FrozenViTL14Tokens(pretrained, device)
    loader = DataLoader(Images(ROOT.parent / "data/things-eeg/Image_set_Resize",
                               paths, visual.preprocess), batch_size=32,
                        shuffle=False, num_workers=2, pin_memory=device == "cuda")
    shape = (len(paths), 257, 768)
    destination = out / "tokens.f16"
    cache = np.memmap(destination, dtype="float16", mode="w+", shape=shape)
    start = time.perf_counter()
    position = 0
    log_file = out / "logs/extract.jsonl"
    for batch_index, pixels in enumerate(loader):
        with torch.no_grad():
            tokens = visual(pixels)
        if tokens.shape != (len(pixels), 257, 768) or not torch.isfinite(tokens).all():
            raise ValueError("invalid visual tokens")
        n = len(pixels)
        cache[position:position + n] = tokens.cpu().half().numpy()
        position += n
        if (batch_index + 1) % 50 == 0 or position == len(paths):
            cache.flush()
            record = {"batches": batch_index + 1, "images": position,
                      "seconds": time.perf_counter() - start}
            with log_file.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    del cache
    expected_bytes = int(np.prod(shape) * 2)
    if position != len(paths) or destination.stat().st_size != expected_bytes:
        raise ValueError("incomplete token cache")
    manifest = {"token_file": str(destination), "shape": shape, "dtype": "float16",
                "train_count": len(train), "val_count": len(val),
                "image_indices": ids, "paths_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(),
                "vit_sha256": source["sha256"], "split_sha256": EXPECTED_SPLIT_SHA,
                "holdout_included": False, "temporary_cache": True}
    (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {"status": "complete_temporary_cache", "bytes": expected_bytes,
               "images": len(paths), "seconds": time.perf_counter() - start,
               "holdout_included": False, "EEG_copied": False}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({"batch": 32, "workers": 2,
        "preprocess": "frozen official OpenCLIP ViT-L/14 transform",
        "split": "E04 Train then Val", "dtype": "float16",
        "deletion_policy": "remove single token file after selected mapper evaluation"}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name()
        if device == "cuda" else None}, indent=2) + "\n")
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        writer.writerow(("token_shape", "passed", shape))
        writer.writerow(("file_bytes", "measured", expected_bytes))
        writer.writerow(("holdout_included", "passed", False))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
