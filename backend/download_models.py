#!/usr/bin/env python3
"""Download authentic weights for VQART.

- VQGAN ImageNet 16384 (2021): HeiBox (University of Heidelberg) — no Hugging Face needed
- OpenAI CLIP ViT-B/32 (2021): Azure CDN (official openai/CLIP URL) — no Hugging Face needed
- Stable Diffusion v1.1 / v1.4 (Aug 2022): Hugging Face Hub (`CompVis/stable-diffusion-v1-*`)

Usage:
  backend/.venv/bin/python backend/download_models.py --vqgan --clip
  backend/.venv/bin/python backend/download_models.py --sd11 --sd14
  backend/.venv/bin/python backend/download_models.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import httpx
from tqdm import tqdm

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
CLIP_DIR = WEIGHTS_DIR / "clip"

VQGAN_CONFIG_URL = "https://heibox.uni-heidelberg.de/f/274fb24ed38341bfa753/?dl=1"
VQGAN_CKPT_URL = "https://heibox.uni-heidelberg.de/f/867b05fc8c4841768640/?dl=1"
VQGAN_CONFIG_PATH = WEIGHTS_DIR / "vqgan_imagenet_f16_16384.yaml"
VQGAN_CKPT_PATH = WEIGHTS_DIR / "vqgan_imagenet_f16_16384.ckpt"

CLIP_VIT_B32_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
)
CLIP_VIT_B32_SHA256 = (
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
)
CLIP_VIT_B32_PATH = CLIP_DIR / "ViT-B-32.pt"


def _download_file(
    url: str, dest: Path, label: str, expected_sha256: str | None = None
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"[download] {label} -> {dest}")
    with httpx.stream(
        "GET", url, follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0)
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or None
        sha = hashlib.sha256() if expected_sha256 else None
        with (
            open(tmp_path, "wb") as f,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=label,
            ) as bar,
        ):
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
                if sha is not None:
                    sha.update(chunk)
                bar.update(len(chunk))

    if sha is not None and sha.hexdigest() != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {label}: got {sha.hexdigest()}, expected {expected_sha256}"
        )

    os.replace(tmp_path, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[ok] {label} ({size_mb:.1f} MB)")


def download_vqgan(force: bool = False) -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if force or not VQGAN_CONFIG_PATH.exists() or VQGAN_CONFIG_PATH.stat().st_size < 100:
        _download_file(VQGAN_CONFIG_URL, VQGAN_CONFIG_PATH, "VQGAN ImageNet config.yaml")
    else:
        print(f"[skip] VQGAN config already present at {VQGAN_CONFIG_PATH}")

    if (
        force
        or not VQGAN_CKPT_PATH.exists()
        or VQGAN_CKPT_PATH.stat().st_size < 100_000_000
    ):
        _download_file(VQGAN_CKPT_URL, VQGAN_CKPT_PATH, "VQGAN ImageNet 16384 .ckpt")
    else:
        size_mb = VQGAN_CKPT_PATH.stat().st_size / (1024 * 1024)
        print(f"[skip] VQGAN ckpt already present ({size_mb:.1f} MB) at {VQGAN_CKPT_PATH}")


def download_clip(force: bool = False) -> None:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    if (
        force
        or not CLIP_VIT_B32_PATH.exists()
        or CLIP_VIT_B32_PATH.stat().st_size < 100_000_000
    ):
        _download_file(
            CLIP_VIT_B32_URL,
            CLIP_VIT_B32_PATH,
            "OpenAI CLIP ViT-B/32",
            expected_sha256=CLIP_VIT_B32_SHA256,
        )
    else:
        size_mb = CLIP_VIT_B32_PATH.stat().st_size / (1024 * 1024)
        print(f"[skip] CLIP ViT-B/32 already present ({size_mb:.1f} MB)")


def download_sd(repo_id: str, label: str) -> bool:
    print(f"[download] {label} ({repo_id}) via Hugging Face Hub...")
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=repo_id,
            ignore_patterns=[
                "*.ckpt",
                "*.safetensors.index.json",
                "flax_model.msgpack",
                "*.onnx",
                "*.onnx_data",
                "*.pb",
                "safety_checker/*",
            ],
        )
        print(f"[ok] {label} cached at {path}")
        return True
    except Exception as exc:
        print(
            f"[warn] Failed to download {label} ({repo_id}): {exc}\n"
            f"       If DNS cannot resolve huggingface.co on this network, switch DNS or "
            f"run this command later on a network with huggingface.co access.",
            file=sys.stderr,
        )
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download VQART model checkpoints")
    parser.add_argument("--vqgan", action="store_true", help="Download VQGAN ImageNet 16384")
    parser.add_argument("--clip", action="store_true", help="Download OpenAI CLIP ViT-B/32")
    parser.add_argument("--sd11", action="store_true", help="Download CompVis/stable-diffusion-v1-1")
    parser.add_argument("--sd14", action="store_true", help="Download CompVis/stable-diffusion-v1-4")
    parser.add_argument("--all", action="store_true", help="Download all models")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    if not any([args.vqgan, args.clip, args.sd11, args.sd14, args.all]):
        args.vqgan = True
        args.clip = True
        args.sd11 = True

    ok = True
    if args.all or args.vqgan:
        download_vqgan(force=args.force)
    if args.all or args.clip:
        download_clip(force=args.force)
    if args.all or args.sd11:
        ok = download_sd("CompVis/stable-diffusion-v1-1", "Stable Diffusion v1.1") and ok
    if args.all or args.sd14:
        ok = download_sd("CompVis/stable-diffusion-v1-4", "Stable Diffusion v1.4") and ok

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
