"""M1.5 raw-image CLI smoke with an explicitly untrained temporary mapper."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import EXPECTED_SPLIT_SHA, LABEL
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            value.update(part)
    return value.hexdigest()


def main():
    out = ROOT / "expresult/M1.5/run_20261127_image_cli_smoke"
    if out.exists():
        raise FileExistsError(out)
    (out / "logs").mkdir(parents=True)
    (out / "figures").mkdir()
    torch.manual_seed(20261127)
    vae = ROOT / "expresult/M1.2/run_20261127_beta01/checkpoints/V2_best.pt"
    vit = ROOT / "expresult/M1.3/pretrained/ViT-L-14.pt"
    image_root = ROOT.parent / "data/things-eeg/Image_set_Resize"
    image = "train_images/00001_aardvark/aardvark_01b.jpg"
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        mapper_path = temp / "UNTRAINED_mapper.pt"
        output_path = temp / "UNTRAINED_image_output.npz"
        model_config = {"token_dim": 768, "queries": 32, "layers": 4,
                        "width": 384, "heads": 6}
        mapper = ImageToEEGMeanLatent(**model_config)
        torch.save({"state_dict": mapper.state_dict(), "model_config": model_config,
                    "vae_sha256": sha256(vae), "representation": LABEL,
                    "split_sha256": EXPECTED_SPLIT_SHA,
                    "training_status": "UNTRAINED_ENGINEERING_SMOKE"}, mapper_path)
        command = [sys.executable, str(ROOT / "scripts/m1_generate.py"),
                   "--image", image, "--image-root", str(image_root),
                   "--vit-checkpoint", str(vit), "--vae-checkpoint", str(vae),
                   "--mapper-checkpoint", str(mapper_path), "--mode", "deterministic",
                   "--output", str(output_path)]
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                   check=True)
        with np.load(output_path, allow_pickle=False) as record:
            shape = list(record["eeg"].shape)
            finite = bool(np.isfinite(record["eeg"]).all())
            unit = str(record["unit"])
            saved_path = str(record["image_paths"][0])
        assert shape == [1, 63, 250] and finite and unit == "whitened_unitless"
        assert saved_path == image
    result = {"status": "passed_engineering_smoke_only", "saved_array_shape": shape,
              "finite": finite, "unit": unit,
              "visual_weights": "official_pretrained_verified",
              "mapper_weights": "random_untrained_temporary_deleted",
              "vae_epoch": 8, "target_EEG_loaded_by_generator": False,
              "generated_array_persisted": False,
              "scientific_image_condition_quality": "not_evaluated"}
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("check", "status", "value"))
        writer.writerow(("saved_array_shape", "passed", shape))
        writer.writerow(("finite", "passed", finite))
        writer.writerow(("target_EEG_used", "passed", False))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps({"image": image,
        "vae": str(vae), "vit": str(vit), "mapper": "temporary random initialization",
        "formal_generation": False}, indent=2) + "\n")
    (out / "run_info.json").write_text(json.dumps({"command": " ".join(sys.argv),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            text=True).strip(), "torch": torch.__version__}, indent=2) + "\n")
    (out / "logs/generate_stdout.log").write_text(completed.stdout)
    (out / "logs/generate_stderr.log").write_text(completed.stderr)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
