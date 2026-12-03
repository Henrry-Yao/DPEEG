"""M1.5 image-only inference CLI. Requires trained, compatible local weights."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_generation import M1ImageToEEG
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from models.m1_residual_diffusion import ConditionalResidualDenoiser, DiffusionSchedule


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def load_mapper(path, vae_path, vit_path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("representation") != LABEL or checkpoint.get("split_sha256") != EXPECTED_SPLIT_SHA:
        raise ValueError("mapper data protocol mismatch")
    if checkpoint.get("vae_sha256") != checksum(vae_path):
        raise ValueError("mapper was trained against a different VAE checkpoint")
    if checkpoint.get("vit_sha256") != checksum(vit_path):
        raise ValueError("mapper was trained against a different visual checkpoint")
    model = ImageToEEGMeanLatent(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def load_diffusion(path, mapper_path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("mapper_sha256") != checksum(mapper_path):
        raise ValueError("diffusion was trained against a different mapper checkpoint")
    model = ConditionalResidualDenoiser(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    schedule = DiffusionSchedule(**checkpoint["schedule_config"]).to(device)
    return model, schedule, checkpoint["residual_mean"], checkpoint["residual_std"]


def main():
    ap = argparse.ArgumentParser(description="Image to 63x250 whitened EEG")
    ap.add_argument("--image", action="append", required=True, help="relative path below --image-root")
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--vit-checkpoint", type=Path, required=True)
    ap.add_argument("--vae-checkpoint", type=Path, required=True)
    ap.add_argument("--mapper-checkpoint", type=Path, required=True)
    ap.add_argument("--diffusion-checkpoint", type=Path)
    ap.add_argument("--mode", choices=("deterministic", "stochastic"), default="deterministic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--subject", choices=tuple(f"sub-{i:02d}" for i in range(1, 11)), default="sub-08")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to overwrite a prior generation artifact")
    if args.mode == "stochastic" and args.diffusion_checkpoint is None:
        raise ValueError("stochastic generation requires a trained diffusion checkpoint")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae_meta = torch.load(args.vae_checkpoint, map_location="cpu", weights_only=False)
    if vae_meta.get("subject", args.subject) != args.subject:
        raise ValueError("VAE checkpoint belongs to a different subject")
    mapper_meta = torch.load(args.mapper_checkpoint, map_location="cpu", weights_only=False)
    if mapper_meta.get("subject", args.subject) != args.subject:
        raise ValueError("Mapper checkpoint belongs to a different subject")
    if args.diffusion_checkpoint is not None:
        diffusion_meta = torch.load(args.diffusion_checkpoint, map_location="cpu", weights_only=False)
        if diffusion_meta.get("subject", args.subject) != args.subject:
            raise ValueError("diffusion checkpoint belongs to a different subject")
    vae, _ = load_m1_vae(args.vae_checkpoint, vae_meta["channel_names"], device)
    visual = FrozenViTL14Tokens(args.vit_checkpoint, device)
    mapper = load_mapper(args.mapper_checkpoint, args.vae_checkpoint,
                         args.vit_checkpoint, device)
    diffusion = schedule = mean = std = None
    if args.mode == "stochastic":
        diffusion, schedule, mean, std = load_diffusion(
            args.diffusion_checkpoint, args.mapper_checkpoint, device)
    system = M1ImageToEEG(visual, mapper, vae, diffusion, schedule, mean, std)
    eeg = system.generate_from_paths(args.image, args.image_root,
                                     seed=args.seed, sample_steps=args.sample_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, eeg=eeg[:, 0].cpu().numpy(),
                        channel_names=np.asarray(vae_meta["channel_names"]),
                        times_seconds=np.arange(250, dtype=np.float32) / 250,
                        image_paths=np.asarray(args.image),
                        unit="whitened_unitless", subject=args.subject,
                        mode=args.mode, seed=args.seed)
    print(json.dumps({"output": str(args.output.resolve()), "shape": list(eeg.shape),
                      "unit": "whitened_unitless", "target_EEG_used": False}))


if __name__ == "__main__":
    main()
