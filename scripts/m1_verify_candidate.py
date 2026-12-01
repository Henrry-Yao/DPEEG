"""Verify the frozen M1 candidate and its historical 200x80 score provenance."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.m1_residual_diffusion import ConditionalResidualDenoiser

MANIFEST = ROOT / "configs/eeg/dpeeg_v4_m1_candidate.json"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def verify():
    manifest = json.loads(MANIFEST.read_text())
    split = digest(ROOT / "expresult/E04/split_manifest.csv")
    if split != manifest["split_sha256"]:
        raise ValueError("E04 split manifest mismatch")
    weights = {name: manifest[name] for name in ("vae", "mapper", "visual")}
    weights.update({f"diffusion_{seed}": row for seed, row in manifest["diffusion"].items()})
    paths = {}
    for name, row in weights.items():
        path = ROOT / row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"weight checksum mismatch: {name}")
        paths[name] = path
    vae = torch.load(paths["vae"], map_location="cpu", weights_only=False)
    mapper = torch.load(paths["mapper"], map_location="cpu", weights_only=False)
    architecture = manifest["architecture"]
    training = manifest["training"]
    if architecture["eeg_shape"] != [63, 250] or architecture["latent_shape"] != [4, 16, 63]:
        raise ValueError("frozen EEG or latent shape mismatch")
    if mapper["model_config"] != architecture["mapper_config"]:
        raise ValueError("frozen Mapper architecture mismatch")
    if vae["epoch"] != training["vae"]["selected_epoch"] or not vae["variational"]:
        raise ValueError("frozen VAE selection mismatch")
    if mapper["epoch"] != training["mapper"]["selected_epoch"]:
        raise ValueError("frozen Mapper selection mismatch")
    vae_run = json.loads((ROOT / "expresult/M1.2/run_20261127_continue_beta01/config.json").read_text())
    mapper_run = json.loads((ROOT / "expresult/M1.3/run_20261127_vit_mapper_cached/config.json").read_text())
    diffusion_run = json.loads((ROOT / "expresult/M1.4/run_20261129_three_seeds/config.json").read_text())
    for field in ("batch", "lr", "seed"):
        if vae_run[field] != training["vae"][field] or mapper_run[field] != training["mapper"][field]:
            raise ValueError(f"frozen VAE/Mapper training mismatch: {field}")
    if vae_run["beta"] != training["vae"]["beta"] or mapper_run["epochs"] != training["mapper"]["max_epochs"]:
        raise ValueError("frozen VAE/Mapper training schedule mismatch")
    for field in ("batch", "lr", "seeds"):
        if diffusion_run[field] != training["diffusion"][field]:
            raise ValueError(f"frozen diffusion training mismatch: {field}")
    if diffusion_run["epochs"] != training["diffusion"]["max_epochs"]:
        raise ValueError("frozen diffusion epoch limit mismatch")
    if vae["split_sha256"] != split or mapper["split_sha256"] != split:
        raise ValueError("upstream split metadata mismatch")
    if mapper["vae_sha256"] != weights["vae"]["sha256"] or mapper["vit_sha256"] != weights["visual"]["sha256"]:
        raise ValueError("Mapper provenance mismatch")
    for seed in manifest["diffusion"]:
        ck = torch.load(paths[f"diffusion_{seed}"], map_location="cpu", weights_only=False)
        if ck["seed"] != int(seed) or ck["epoch"] != 25 or ck["split_sha256"] != split:
            raise ValueError(f"diffusion training metadata mismatch: {seed}")
        for key, weight in (("mapper_sha256", "mapper"), ("vae_sha256", "vae"), ("vit_sha256", "visual")):
            if ck[key] != weights[weight]["sha256"]:
                raise ValueError(f"diffusion weight provenance mismatch: {seed}, {key}")
        if ck["schedule_config"] != {"steps": 1000, "beta_start": .0001, "beta_end": .02}:
            raise ValueError("diffusion schedule mismatch")
        if ck["model_config"] != architecture["diffusion_config"] or ck["epoch"] != training["diffusion"]["selected_epoch"]:
            raise ValueError("frozen diffusion architecture or selection mismatch")
        model = ConditionalResidualDenoiser(**ck["model_config"])
        if sum(parameter.numel() for parameter in model.parameters()) != architecture["diffusion_parameters"]:
            raise ValueError("diffusion parameter count mismatch")
        model.load_state_dict(ck["state_dict"], strict=True)
        run = ROOT / f"expresult/M1.6/run_20261129_official_test_80_seed{seed}"
        config = json.loads((run / "config.json").read_text())
        info = json.loads((run / "run_info.json").read_text())
        if info["git_head"] != manifest["recorded_git_head"] or config["sample_steps"] != 20 or config["draws"] != 80 or config["clip_x0"] != 3.:
            raise ValueError(f"official-test run protocol mismatch: {seed}")
        for key, weight in (("vae_checkpoint", "vae"), ("mapper_checkpoint", "mapper"),
                            ("vit_checkpoint", "visual"), ("diffusion_checkpoint", f"diffusion_{seed}")):
            if Path(config[key]).resolve() != paths[weight].resolve():
                raise ValueError(f"official-test checkpoint path mismatch: {seed}, {key}")
    aggregate = ROOT / manifest["official_test_record"]
    summary = json.loads((aggregate / "summary.json").read_text())
    info = json.loads((aggregate / "run_info.json").read_text())
    if info["git_head"] != manifest["recorded_git_head"] or summary["model_seeds"] != [20261129, 20261130, 20261201]:
        raise ValueError("aggregate provenance mismatch")
    for name, key in (("single_draw", "DPEEG_1_draw"), ("mean_80", "DPEEG_80_mean")):
        measured = summary["aggregate"][key]["mean"]
        for metric, expected in manifest["official_test_mean_three_seeds"][name].items():
            if abs(measured[metric] - expected) > 1e-10:
                raise ValueError(f"aggregate metric mismatch: {name}, {metric}")
    source_files = ("main.py", "eeg_pipeline/m1_cli.py", "eeg_pipeline/m1_generation.py",
                    "eeg_pipeline/m1_metrics.py", "eeg_pipeline/m1_visualize.py",
                    "eeg_pipeline/m1_vae_interface.py", "eeg_pipeline/m1_visual_tokens.py",
                    "models/m1_residual_diffusion.py", "models/m1_crossmodal_mapper.py",
                    "models/m1_spatiotemporal_vae_rank64.py",
                    "scripts/m1_train_residual_diffusion.py", "scripts/m1_sample_many.py",
                    "scripts/m1_evaluate_many.py", "scripts/m1_visualize_many.py",
                    "scripts/m1_test_80_evaluate.py", "scripts/m1_aggregate_test_80.py")
    return {"status": "verified_frozen_M1_candidate", "subject": manifest["subject"],
            "weights": {name: {"path": str(path.relative_to(ROOT)), "sha256": weights[name]["sha256"]}
                        for name, path in paths.items()},
            "recorded_git_head": manifest["recorded_git_head"],
            "official_test_record": manifest["official_test_record"],
            "official_test_status": manifest["official_test_status"],
            "current_M1_sources_in_recorded_commit": False,
            "current_source_sha256": {name: digest(ROOT / name) for name in source_files},
            "verified_model_seeds": list(manifest["diffusion"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = verify()
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
