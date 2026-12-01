"""Record M1.3-M1.5 engineering checks; synthetic visual tokens only."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_generation import M1ImageToEEG
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from models.m1_residual_diffusion import ConditionalResidualDenoiser, DiffusionSchedule, ddim_sample


def save(stage, config, rows, summary, info):
    folder = ROOT / "expresult" / stage / "run_20261127_preflight"
    if folder.exists():
        raise FileExistsError(folder)
    (folder / "logs").mkdir(parents=True)
    (folder / "figures").mkdir()
    with (folder / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "status", "value"])
        writer.writeheader()
        writer.writerows(rows)
    for name, content in (("config.json", config), ("summary.json", summary),
                          ("run_info.json", info)):
        (folder / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    (folder / "logs/smoke.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main():
    start = time.perf_counter()
    torch.manual_seed(20261127)
    data = ROOT.parent / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt"
    split = ROOT / "expresult/E04/split_manifest.csv"
    train = DPEEGProcessedDataset(data, split, "Train")
    checkpoint = ROOT / "expresult/M1.2/run_20261127_beta01/checkpoints/V2_best.pt"
    vae, metadata = load_m1_vae(checkpoint, train.channel_names)
    tokens = torch.randn(1, 257, 768)
    mapper = ImageToEEGMeanLatent()
    mapper.train()
    latent = mapper(tokens)
    (latent.square().mean()).backward()
    mapper_grad = all(p.grad is None or torch.isfinite(p.grad).all()
                      for p in mapper.parameters())
    mapper.eval()
    with torch.no_grad():
        output = M1ImageToEEG(None, mapper, vae).generate_from_tokens(tokens)
    denoiser = ConditionalResidualDenoiser()
    schedule = DiffusionSchedule(steps=20)
    step = torch.tensor([5])
    residual = torch.randn_like(latent)
    noisy, noise = schedule.noisy(residual, step)
    predicted = denoiser(noisy, step, tokens, latent.detach())
    (predicted - noise).square().mean().backward()
    denoiser_grad = all(p.grad is None or torch.isfinite(p.grad).all()
                        for p in denoiser.parameters())
    denoiser.eval()
    with torch.no_grad():
        sampled = ddim_sample(denoiser, schedule, tokens, latent.detach(),
                              sample_steps=4, generator=torch.Generator().manual_seed(7))
    common = {"command": " ".join(sys.argv), "torch": torch.__version__,
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                   cwd=ROOT, text=True).strip(),
              "seed": 20261127, "seconds": time.perf_counter() - start,
              "eeg_representation": LABEL, "split_sha256": EXPECTED_SPLIT_SHA,
              "holdout_accessed": False}
    checks = {
        "M1.3": ([{"check": "synthetic_tokens_to_latent", "status": "passed", "value": str(list(latent.shape))},
                  {"check": "mapper_finite_gradient", "status": "passed" if mapper_grad else "failed", "value": str(mapper_grad)},
                  {"check": "mapper_parameters", "status": "measured", "value": str(sum(p.numel() for p in mapper.parameters()))}],
                 {"status": "engineering_preflight_only", "visual_checkpoint": "not_available_locally",
                  "mapper_trained": False, "G2_condition_gain": "not_tested"}),
        "M1.4": ([{"check": "synthetic_noise_prediction", "status": "passed", "value": str(list(predicted.shape))},
                  {"check": "denoiser_finite_gradient", "status": "passed" if denoiser_grad else "failed", "value": str(denoiser_grad)},
                  {"check": "ddim_output", "status": "passed", "value": str(list(sampled.shape))},
                  {"check": "denoiser_parameters", "status": "measured", "value": str(sum(p.numel() for p in denoiser.parameters()))}],
                 {"status": "engineering_preflight_only", "diffusion_trained": False,
                  "G2_passed": False, "generation_quality": "not_tested"}),
        "M1.5": ([{"check": "synthetic_visual_tokens_to_pretrained_decoder", "status": "passed", "value": str(list(output.shape))},
                  {"check": "output_finite", "status": "passed" if torch.isfinite(output).all() else "failed", "value": str(bool(torch.isfinite(output).all()))}],
                 {"status": "interface_preflight_only", "raw_image_to_EEG": "blocked_by_untrained_mapper_and_missing_local_visual_checkpoint",
                  "target_EEG_used_as_inference_input": False})}
    for stage, (rows, summary) in checks.items():
        save(stage, {"subject": "sub-08", "latent_shape": [4, 16, 63],
                     "visual_tokens": [257, 768], "source_vae_checkpoint": str(checkpoint),
                     "synthetic_tokens_only": True}, rows, summary, common)
    print(json.dumps({"M1.3": checks["M1.3"][1], "M1.4": checks["M1.4"][1],
                      "M1.5": checks["M1.5"][1]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
