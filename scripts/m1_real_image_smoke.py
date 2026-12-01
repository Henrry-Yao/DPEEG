"""One real Train image/EEG paired M1.3 forward/backward step; no formal training."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_image_pairs import StimulusImageEEG
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def main():
    out = ROOT / "expresult/M1.3/run_20261127_real_image_smoke"
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    torch.manual_seed(20261127)
    torch.set_num_threads(4)
    visual_path = ROOT / "expresult/M1.3/pretrained/ViT-L-14.pt"
    vae_path = ROOT / "expresult/M1.2/run_20261127_beta01/checkpoints/V2_best.pt"
    train = DPEEGProcessedDataset(
        ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt",
        ROOT / "expresult/E04/split_manifest.csv", "Train")
    visual = FrozenViTL14Tokens(visual_path, "cpu")
    vae, _ = load_m1_vae(vae_path, train.channel_names)
    sample = StimulusImageEEG(train,
        ROOT.parent / "data/things-eeg/Image_set_Resize", visual.preprocess)[0]
    with torch.no_grad():
        tokens = visual(sample["image"][None])
        mu, _ = vae.encode(sample["eeg_trials"][:, None])
        target = mu.mean(0, keepdim=True)
    mapper = ImageToEEGMeanLatent()
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    predicted = mapper(tokens)
    loss = F.mse_loss(predicted, target)
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
    if not torch.isfinite(loss) or not torch.isfinite(gradient):
        raise FloatingPointError("nonfinite real-pair smoke")
    optimizer.step()
    with torch.no_grad():
        eeg_shape = list(vae.decode(mapper(tokens)).shape)
    result = {"status": "passed_one_step_smoke_only", "image_index": sample["image_index"],
              "image_path": sample["image_path"], "tokens_shape": list(tokens.shape),
              "target_mu_shape": list(target.shape), "predicted_mu_shape": list(predicted.shape),
              "decoded_shape": eeg_shape, "initial_latent_mse": float(loss),
              "gradient_norm_before_clip": float(gradient),
              "optimizer_steps": 1, "mapper_checkpoint_saved": False,
              "vae_epoch": 8, "visual_sha256": sha256(visual_path),
              "representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "holdout_accessed": False,
              "scientific_condition_gain": "not_evaluated"}
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        for key in ("tokens_shape", "target_mu_shape", "predicted_mu_shape",
                    "decoded_shape", "initial_latent_mse", "gradient_norm_before_clip"):
            writer.writerow((key, "measured", result[key]))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({"seed": 20261127, "train_stimuli_used": 1,
        "vae": str(vae_path), "visual": str(visual_path),
        "optimizer": "AdamW", "lr": 1e-4, "formal_training": False}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(),
        "torch": torch.__version__}, indent=2) + "\n")
    (out / "logs/smoke.jsonl").write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
