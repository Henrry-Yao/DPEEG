"""Measure one real paired ViT-L/14 -> Mapper -> VAE-mu GPU step."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_image_pairs import StimulusImageEEG
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU smoke requires CUDA")
    if args.output.exists():
        raise FileExistsError(args.output)
    (args.output / "logs").mkdir(parents=True)
    (args.output / "figures").mkdir()
    torch.manual_seed(20261127)
    start = time.perf_counter()
    train = DPEEGProcessedDataset(
        ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt",
        ROOT / "expresult/E04/split_manifest.csv", "Train")
    vae, metadata = load_m1_vae(args.vae_checkpoint, train.channel_names, "cuda")
    visual_path = ROOT / "expresult/M1.3/pretrained/ViT-L-14.pt"
    visual = FrozenViTL14Tokens(visual_path, "cuda")
    dataset = StimulusImageEEG(train,
        ROOT.parent / "data/things-eeg/Image_set_Resize", visual.preprocess)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=0,
                        pin_memory=True)
    mapper = ImageToEEGMeanLatent().cuda().train()
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=1e-4)
    batch = next(iter(loader))
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        tokens = visual(batch["image"].cuda(non_blocking=True))
        trials = batch["eeg_trials"].cuda(non_blocking=True)
        target, _ = vae.encode(trials.reshape(args.batch * 4, 1, 63, 250))
        target = target.reshape(args.batch, 4, 4, 16, 63).mean(1)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = mapper(tokens)
        loss = F.mse_loss(prediction.float(), target.float())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise FloatingPointError("nonfinite GPU smoke")
    optimizer.step()
    torch.cuda.synchronize()
    result = {"status": "passed_one_step_GPU_smoke_only", "batch": args.batch,
              "tokens_shape": list(tokens.shape), "target_mu_shape": list(target.shape),
              "mapper_mu_shape": list(prediction.shape),
              "latent_mse_untrained": float(loss), "grad_norm_preclip": float(norm),
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "seconds": time.perf_counter() - start, "vae_epoch": metadata["epoch"],
              "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "holdout_accessed": False, "mapper_checkpoint_saved": False,
              "scientific_condition_gain": "not_tested"}
    with (args.output / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        for key in ("batch", "tokens_shape", "target_mu_shape", "mapper_mu_shape",
                    "latent_mse_untrained", "cuda_peak_allocated_bytes", "seconds"):
            writer.writerow((key, "measured", result[key]))
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "config.json").write_text(json.dumps({"batch": args.batch,
        "vae": str(args.vae_checkpoint.resolve()), "visual": str(visual_path),
        "optimizer": "AdamW", "lr": 1e-4, "formal_training": False}, indent=2) + "\n")
    (args.output / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}, indent=2) + "\n")
    (args.output / "logs/smoke.jsonl").write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
