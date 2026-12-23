"""Authentic 2021 VQGAN+CLIP image generator (Katherine Crowson method).

Uses CompVis `vqgan_imagenet_f16_16384` + OpenAI CLIP `ViT-B/32` running in
float32 on Apple Silicon MPS (with graceful CPU fallback). Supports:
- Classic `|`-delimited multi-prompt syntax with weights (`prompt:weight`)
- Deterministic random codebook init (txt2img)
- Encoded init image with MSE latent anchoring (img2img)
- Live intermediate JPEG preview callbacks & immediate cancellation
"""

from __future__ import annotations

import io
import math
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from .vqgan_arch import VQModel, load_vqgan_model

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
VQGAN_CONFIG_PATH = WEIGHTS_DIR / "vqgan_imagenet_f16_16384.yaml"
VQGAN_CKPT_PATH = WEIGHTS_DIR / "vqgan_imagenet_f16_16384.ckpt"
CLIP_WEIGHT_CACHE = WEIGHTS_DIR / "clip"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClampWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor):
        ctx.save_for_backward(input, min_val, max_val)
        return input.clamp(min_val, max_val)

    @staticmethod
    def backward(ctx, grad_in: torch.Tensor):
        input, min_val, max_val = ctx.saved_tensors
        return (
            grad_in * (grad_in * (input - input.clamp(min_val, max_val)) >= 0),
            None,
            None,
        )


clamp_with_grad = ClampWithGrad.apply


class _FastPatchEmbed(nn.Module):
    """Exact drop-in replacement for ViT-B/32 conv1 (k=32, s=32) that avoids
    an ~8s/step PyTorch MPS conv2d_backward bottleneck (~50x faster on Apple Silicon)."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.patch = int(conv.kernel_size[0])
        self.out_ch = int(conv.out_channels)
        self.register_buffer("weight", conv.weight.detach().reshape(self.out_ch, -1))
        self.register_buffer(
            "bias",
            conv.bias.detach().clone() if conv.bias is not None else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch
        gh, gw = h // p, w // p
        patches = (
            x.reshape(b, c, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, gh * gw, c * p * p)
        )
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(patches, self.weight.to(x.dtype), bias)
        return out.permute(0, 2, 1).reshape(b, self.out_ch, gh, gw)


class MakeCutouts(nn.Module):
    """MPS-safe pure-PyTorch multi-scale cutout augmentation for CLIP guidance."""

    def __init__(self, cut_size: int, cutn: int, cut_pow: float = 1.0) -> None:
        super().__init__()
        self.cut_size = cut_size
        self.cutn = cutn
        self.cut_pow = cut_pow
        self.register_buffer(
            "mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        side_y, side_x = input.shape[2:4]
        max_size = min(side_x, side_y)
        min_size = min(max_size, self.cut_size)
        cutouts: List[torch.Tensor] = []

        for _ in range(self.cutn):
            u = torch.rand((), device=input.device).item() ** self.cut_pow
            size = int(u * (max_size - min_size) + min_size)
            size = max(1, min(size, max_size))
            offset_x = (
                torch.randint(0, max(1, side_x - size + 1), (1,)).item()
                if side_x > size
                else 0
            )
            offset_y = (
                torch.randint(0, max(1, side_y - size + 1), (1,)).item()
                if side_y > size
                else 0
            )
            cutout = input[:, :, offset_y : offset_y + size, offset_x : offset_x + size]
            cutout = F.interpolate(
                cutout,
                size=(self.cut_size, self.cut_size),
                mode="bilinear",
                align_corners=False,
            )
            # Random horizontal flip (50%)
            if torch.rand(()).item() < 0.5:
                cutout = torch.flip(cutout, dims=[3])
            cutouts.append(cutout)

        batch = torch.cat(cutouts, dim=0)

        # MPS-native random spatial jitter (avoids slow CPU grid_sampler_2d_backward fallback)
        # Apply small random crop-and-resize zoom jitter per batch item via slices
        b, _, bh, bw = batch.shape
        if bh >= 24 and bw >= 24:
            dy = torch.randint(-4, 5, (1,)).item()
            dx = torch.randint(-4, 5, (1,)).item()
            batch = torch.roll(batch, shifts=(dy, dx), dims=(2, 3))

        # Random brightness & contrast jitter for crisp composition
        bright = 1.0 + (torch.rand(b, 1, 1, 1, device=batch.device) - 0.5) * 0.14
        contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=batch.device) - 0.5) * 0.14
        mean_val = batch.mean(dim=(2, 3), keepdim=True)
        batch = ((batch - mean_val) * contrast + mean_val) * bright
        batch = batch.clamp(0.0, 1.0)

        # Small Gaussian noise (classic Crowson stabilizer)
        noise_scale = torch.rand(b, 1, 1, 1, device=batch.device) * 0.05
        batch = (batch + torch.randn_like(batch) * noise_scale).clamp(0.0, 1.0)

        # Normalize for CLIP
        batch = (batch - self.mean.to(batch.device)) / self.std.to(batch.device)
        return batch


def parse_prompt(prompt_str: str) -> Tuple[str, float]:
    """Parse classic `text:weight` prompt token."""
    vals = prompt_str.rsplit(":", 1)
    if len(vals) == 2:
        text, weight_s = vals[0].strip(), vals[1].strip()
        try:
            return text, float(weight_s)
        except ValueError:
            pass
    return prompt_str.strip(), 1.0


def spherical_distance_loss(embed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Katherine Crowson's spherical distance loss in CLIP embedding space."""
    input_normed = F.normalize(embed.unsqueeze(1), dim=2)
    embed_normed = F.normalize(target.unsqueeze(0), dim=2)
    dists = input_normed.sub(embed_normed).norm(dim=2).div(2).arcsin().pow(2).mul(2)
    return dists


def tensor_to_pil(img_01: torch.Tensor) -> Image.Image:
    arr = (
        img_01.detach()
        .clamp(0.0, 1.0)[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")


def pil_to_bytes(image: Image.Image, fmt: str = "PNG", quality: int = 85) -> bytes:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    else:
        image.save(buf, format="PNG")
    return buf.getvalue()


def prepare_init_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop and resize init image to exact target dimensions."""
    img = image.convert("RGB")
    src_w, src_h = img.size
    target_ratio = width / height
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        new_w = int(round(src_h * target_ratio))
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(round(src_w / target_ratio))
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))
    return img.resize((width, height), Image.Resampling.LANCZOS)


class VQGANClipRunner:
    """Lazy-loading manager for authentic 2021 VQGAN+CLIP on Apple Silicon MPS."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._vqgan: Optional[VQModel] = None
        self._clip_model = None
        self._z_min: Optional[torch.Tensor] = None
        self._z_max: Optional[torch.Tensor] = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._vqgan is not None and self._clip_model is not None

    def weights_status(self) -> Dict:
        vqgan_ok = (
            VQGAN_CONFIG_PATH.exists()
            and VQGAN_CKPT_PATH.exists()
            and VQGAN_CKPT_PATH.stat().st_size > 100_000_000
        )
        clip_pt = CLIP_WEIGHT_CACHE / "ViT-B-32.pt"
        clip_default = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
        clip_ok = (clip_pt.exists() and clip_pt.stat().st_size > 100_000_000) or (
            clip_default.exists() and clip_default.stat().st_size > 100_000_000
        )
        return {
            "id": "vqgan",
            "name": "VQGAN + CLIP",
            "year": 2021,
            "checkpoint": "vqgan_imagenet_f16_16384 + OpenAI CLIP ViT-B/32",
            "cached": bool(vqgan_ok and clip_ok),
            "vqgan_cached": vqgan_ok,
            "clip_cached": clip_ok,
            "loaded": self.is_loaded,
        }

    def ensure_loaded(
        self, status_cb: Optional[Callable[[str], None]] = None
    ) -> None:
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            status = self.weights_status()
            if not status["vqgan_cached"] or not status["clip_cached"]:
                from download_models import download_clip, download_vqgan

                if not status["vqgan_cached"]:
                    if status_cb:
                        status_cb("Downloading VQGAN ImageNet 16384 weights from HeiBox...")
                    download_vqgan()
                if not status["clip_cached"]:
                    if status_cb:
                        status_cb("Downloading OpenAI CLIP ViT-B/32 weights...")
                    download_clip()

            if status_cb:
                status_cb(f"Loading VQGAN ImageNet 16384 onto {self.device.type.upper()}...")
            self._vqgan = load_vqgan_model(
                VQGAN_CONFIG_PATH, VQGAN_CKPT_PATH, self.device
            )
            emb = self._vqgan.quantize.embedding.weight
            self._z_min = emb.min(dim=0).values[None, :, None, None].detach()
            self._z_max = emb.max(dim=0).values[None, :, None, None].detach()

            if status_cb:
                status_cb(f"Loading OpenAI CLIP ViT-B/32 onto {self.device.type.upper()}...")
            CLIP_WEIGHT_CACHE.mkdir(parents=True, exist_ok=True)
            download_root = str(CLIP_WEIGHT_CACHE)
            default_clip = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
            if not (CLIP_WEIGHT_CACHE / "ViT-B-32.pt").exists() and default_clip.exists():
                download_root = str(default_clip.parent)

            clip_model, _ = clip.load(
                "ViT-B/32",
                device="cpu",
                jit=False,
                download_root=download_root,
            )
            clip_model = clip_model.float().eval().requires_grad_(False).to(self.device)
            if (
                self.device.type == "mps"
                and isinstance(clip_model.visual.conv1, nn.Conv2d)
                and clip_model.visual.conv1.kernel_size == clip_model.visual.conv1.stride
                and clip_model.visual.conv1.kernel_size[0] == clip_model.visual.conv1.kernel_size[1]
            ):
                clip_model.visual.conv1 = _FastPatchEmbed(clip_model.visual.conv1).to(
                    self.device
                )
            self._clip_model = clip_model

    def generate_stream(
        self,
        *,
        prompt: str,
        mode: str = "txt2img",
        init_image: Optional[Image.Image] = None,
        width: int = 384,
        height: int = 384,
        steps: int = 150,
        seed: int = 42,
        step_size: float = 0.12,
        cutn: int = 32,
        cut_pow: float = 1.0,
        init_weight: float = 0.0,
        preview_every: int = 5,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict]:
        """Run VQGAN+CLIP optimization, yielding SSE event dictionaries."""
        t0 = time.perf_counter()

        # Validate & snap dims to multiples of 16 (VQGAN f16 factor)
        width = max(128, min(768, (int(width) // 16) * 16))
        height = max(128, min(768, (int(height) // 16) * 16))
        steps = max(5, min(600, int(steps)))
        cutn = max(4, min(64, int(cutn)))
        step_size = max(0.01, min(0.5, float(step_size)))

        status_msgs: List[str] = []
        self.ensure_loaded(status_cb=status_msgs.append)
        for msg in status_msgs:
            yield {"event": "status", "data": {"message": msg, "stage": "loading"}}

        assert self._vqgan is not None and self._clip_model is not None
        assert self._z_min is not None and self._z_max is not None

        # Parse multi-prompt syntax: "prompt A | prompt B:0.6 | ugly:-0.5"
        raw_parts = [p.strip() for p in prompt.split("|") if p.strip()]
        if not raw_parts:
            raise ValueError("Prompt cannot be empty.")

        parsed_prompts: List[Tuple[str, float]] = [parse_prompt(p) for p in raw_parts]
        tokens = clip.tokenize([t for t, _ in parsed_prompts], truncate=True).to(
            self.device
        )
        with torch.no_grad():
            text_embeds = self._clip_model.encode_text(tokens).float()
        weights = torch.tensor(
            [w for _, w in parsed_prompts], device=self.device, dtype=torch.float32
        )
        # Keep sign semantics identical to original VQGAN+CLIP scripts
        if weights.sum().abs().item() < 1e-6:
            weights = torch.ones_like(weights)
        prompt_weights = weights

        # Deterministic seeding
        torch.manual_seed(int(seed))
        gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed))

        # Initialize latent z
        z_orig: Optional[torch.Tensor] = None
        effective_init_weight = float(init_weight)
        if mode == "img2img" and init_image is not None:
            yield {
                "event": "status",
                "data": {
                    "message": f"Encoding starting image ({width}x{height}) into VQGAN codebook...",
                    "stage": "encoding",
                },
            }
            prepared = prepare_init_image(init_image, width, height)
            x_init = TF.to_tensor(prepared).unsqueeze(0).to(self.device, dtype=torch.float32)
            with torch.no_grad():
                z_start = self._vqgan.encode_to_z(x_init)
            z = z_start.detach().clone()
            z_orig = z_start.detach().clone()
            if effective_init_weight <= 0.0:
                effective_init_weight = 0.5
        else:
            z = self._vqgan.sample_random_z(height, width, gen_cpu, self.device)
            z_orig = z.detach().clone()

        z.requires_grad_(True)
        opt = torch.optim.Adam([z], lr=step_size)

        cut_size = int(self._clip_model.visual.input_resolution)
        make_cutouts = MakeCutouts(cut_size=cut_size, cutn=cutn, cut_pow=cut_pow).to(
            self.device
        )

        yield {
            "event": "status",
            "data": {
                "message": f"Optimizing latent grid ({width // 16}x{height // 16} tokens) with CLIP ViT-B/32...",
                "stage": "generating",
            },
        }

        # Emit initial step 0 frame so user sees the codebook/init starting point
        with torch.no_grad():
            init_out = self._vqgan.decode_from_z(z)
            init_pil = tensor_to_pil(init_out)
        yield {
            "event": "step",
            "data": {
                "step": 0,
                "total_steps": steps,
                "loss": None,
                "elapsed": round(time.perf_counter() - t0, 2),
                "image": _b64_data_url(pil_to_bytes(init_pil, "JPEG", 82), "image/jpeg"),
            },
        }

        last_loss = 0.0
        completed_step = 0
        cancelled = False

        for step in range(1, steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            opt.zero_grad(set_to_none=True)
            out = self._vqgan.decode_from_z(z)

            # Classic Crowson augmentation + CLIP visual encoding
            cutouts = make_cutouts(out.clamp(0.0, 1.0))
            img_embeds = self._clip_model.encode_image(cutouts).float()

            # Weighted spherical distance across all prompts
            dists = spherical_distance_loss(img_embeds, text_embeds)  # (cutn, num_prompts)
            mean_per_prompt = dists.mean(dim=0)
            loss = (mean_per_prompt * prompt_weights).sum() / prompt_weights.abs().sum()

            # Optional init-image anchoring (classic img2img preservation)
            if z_orig is not None and mode == "img2img" and effective_init_weight > 0.0:
                loss = loss + effective_init_weight * F.mse_loss(z, z_orig)

            loss_val = float(loss.detach().cpu().item())
            if math.isnan(loss_val) or math.isinf(loss_val):
                raise RuntimeError(
                    "VQGAN+CLIP encountered NaN/Inf loss. Try lowering step size."
                )
            last_loss = loss_val

            loss.backward()
            opt.step()

            # Keep z within codebook bounds while preserving gradient flow
            with torch.no_grad():
                z.copy_(clamp_with_grad(z, self._z_min, self._z_max))

            completed_step = step

            if step % preview_every == 0 or step == steps:
                with torch.no_grad():
                    preview_pil = tensor_to_pil(out)
                if step < steps:
                    yield {
                        "event": "step",
                        "data": {
                            "step": step,
                            "total_steps": steps,
                            "loss": round(loss_val, 4),
                            "elapsed": round(time.perf_counter() - t0, 2),
                            "image": _b64_data_url(
                                pil_to_bytes(preview_pil, "JPEG", 82), "image/jpeg"
                            ),
                        },
                    }

        # Final high-quality PNG decode
        with torch.no_grad():
            final_out = self._vqgan.decode_from_z(z)
            final_pil = tensor_to_pil(final_out)

        yield {
            "event": "done",
            "data": {
                "model": "vqgan",
                "mode": mode,
                "prompt": prompt,
                "seed": int(seed),
                "width": width,
                "height": height,
                "steps": completed_step,
                "total_steps": steps,
                "cancelled": cancelled,
                "loss": round(last_loss, 4),
                "elapsed": round(time.perf_counter() - t0, 2),
                "image": _b64_data_url(pil_to_bytes(final_pil, "PNG"), "image/png"),
            },
        }


def _b64_data_url(raw: bytes, mime: str) -> str:
    import base64

    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
