"""Verify the single official OpenAI CLIP ViT-L/14 checkpoint download."""
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "expresult/M1.3/pretrained"
PART = FOLDER / "ViT-L-14.pt.part"
FINAL = FOLDER / "ViT-L-14.pt"
URL = "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
SIZE = 932768134
MD5_HEADER = "CW2xr1abKE63aziBU0gi2Q=="


def main():
    if not PART.is_file() or FINAL.exists():
        raise FileNotFoundError("expected one unverified .part file and no final file")
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with PART.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            md5.update(block)
            sha256.update(block)
    if PART.stat().st_size != SIZE or md5.digest() != base64.b64decode(MD5_HEADER):
        raise ValueError("download does not match official Content-Length and Content-MD5")
    PART.rename(FINAL)
    result = {"source": URL, "bytes": SIZE, "content_md5_base64": MD5_HEADER,
              "sha256": sha256.hexdigest(), "checkpoint": str(FINAL),
              "verified": True, "visual_features_cached": False}
    (FOLDER / "source.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
