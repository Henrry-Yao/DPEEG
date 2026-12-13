"""Image-only inference for the frozen sub-08 M3 anchored B-L4 Mapper."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from scripts.m1_train_mapper_cached import checksum

MANIFEST = ROOT / "configs/eeg/m3_b_l4_candidate.json"


def verified_path(record, name):
    path = ROOT / record[name]["path"]
    if not path.is_file() or checksum(path) != record[name]["sha256"]:
        raise ValueError(f"missing or changed {name}: {path}")
    return path


@torch.no_grad()
def generate(image_paths, image_root, manifest=MANIFEST, batch=8):
    record = json.loads(Path(manifest).read_text())
    if record["subject"] != "sub-08" or record["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise ValueError("candidate manifest protocol mismatch")
    vae_path = verified_path(record, "vae")
    mapper_path = verified_path(record, "mapper")
    visual_path = verified_path(record, "visual")
    anchor_path = verified_path(record, "anchors")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anchors = torch.load(anchor_path, map_location="cpu", weights_only=False)
    ck = torch.load(mapper_path, map_location="cpu", weights_only=False)
    if (anchors["subject"] != "sub-08" or anchors["vae_sha256"] != record["vae"]["sha256"]
            or anchors["split_sha256"] != EXPECTED_SPLIT_SHA
            or anchors["representation"] != LABEL or ck["subject"] != "sub-08"
            or ck["mode"] != "B" or ck["loss_arm"] != "L4"
            or ck["vae_sha256"] != record["vae"]["sha256"]
            or ck["vit_sha256"] != record["visual"]["sha256"]
            or ck["anchor_sha256"] != record["anchors"]["sha256"]
            or ck["split_sha256"] != EXPECTED_SPLIT_SHA or ck["representation"] != LABEL):
        raise ValueError("B-L4 checkpoint/anchor provenance mismatch")
    vae, vae_ck = load_m1_vae(vae_path, record["channel_names"], device)
    if vae_ck.get("subject", "sub-08") != "sub-08":
        raise ValueError("VAE subject mismatch")
    visual = FrozenViTL14Tokens(visual_path, device)
    mapper = ImageToEEGMeanLatent(**ck["model_config"]).to(device).eval()
    mapper.load_state_dict(ck["state_dict"], strict=True)
    zbar = anchors["zbar"].to(device).float()
    xbar = anchors["xbar"].to(device).float()
    decoded_anchor = vae.decode(zbar)[:, 0].float()
    if not torch.allclose(decoded_anchor.cpu()[0], anchors["decoder_zbar"], atol=1e-6, rtol=1e-6):
        raise ValueError("Decoder anchor does not match frozen artifact")
    if not torch.equal(xbar + (decoded_anchor - decoded_anchor), xbar[None]):
        raise AssertionError("B(g=0) must exactly equal Train-mean")
    root = Path(image_root).resolve()
    predictions = []
    for start in range(0, len(image_paths), batch):
        pixels = []
        for image_path in image_paths[start:start + batch]:
            path = (root / image_path).resolve()
            path.relative_to(root)
            with Image.open(path) as handle:
                pixels.append(visual.preprocess(handle.convert("RGB")))
        tokens = visual(torch.stack(pixels))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mapped = mapper(tokens).float()
        latent = zbar + (mapped - zbar)
        eeg = xbar + (vae.decode(latent)[:, 0].float() - decoded_anchor)
        if not torch.isfinite(eeg).all():
            raise FloatingPointError("nonfinite B-L4 EEG")
        predictions.append(eeg.cpu())
    return torch.cat(predictions), record["channel_names"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", action="append", required=True,
                        help="image path relative to --image-root")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or args.batch < 1:
        raise ValueError("output already exists or batch is invalid")
    prediction, channels = generate(args.image, args.image_root, args.manifest, args.batch)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, eeg=prediction.numpy(),
                        image_paths=np.asarray(args.image),
                        channel_names=np.asarray(channels),
                        times_seconds=np.arange(250, dtype=np.float32) / 250,
                        subject="sub-08", unit="whitened_unitless",
                        mode="M3_B_L4_deterministic_mean", target_EEG_used=False)
    print(json.dumps({"output": str(output), "shape": list(prediction.shape),
                      "target_EEG_used": False}))


if __name__ == "__main__":
    main()
