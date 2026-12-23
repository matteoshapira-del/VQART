"""Authentic 2022 Stable Diffusion v1.1 & v1.4 runner (Apple Silicon MPS).

- `sd-v1-1`: `CompVis/stable-diffusion-v1-1` (Aug 2022 — the very first SD release)
- `sd-v1-4`: `CompVis/stable-diffusion-v1-4` (Aug 2022 — first wide public release)

Uses `torch.float32` on MPS to prevent legacy half-precision NaN/black output bugs,
shares components between txt2img and img2img (zero duplicate RAM), and emits fast
live denoising previews via the SD 1.x 4x3 latent-to-RGB matrix.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import torch
from PIL import Image

from .vqgan_clip import prepare_init_image

SD_MODELS: Dict[str, Dict] = {
    "sd-v1-1": {
        "name": "Stable Diffusion v1.1",
        "repo_id": "CompVis/stable-diffusion-v1-1",
        "year": 2022,
        "date": "Aug 2022",
        "description": "The literal first Stable Diffusion checkpoint (237k steps at 256px, 194k at 512px).",
    },
    "sd-v1-4": {
        "name": "Stable Diffusion v1.4",
        "repo_id": "CompVis/stable-diffusion-v1-4",
        "year": 2022,
        "date": "Aug 2022",
        "description": "First broadly released public checkpoint (225k additional aesthetic steps at 512px).",
    },
}

# Standard SD 1.x 4-channel latent -> RGB preview approximation matrix (zero VAE cost)
_LATENT_TO_RGB = np.array(
    [
        [0.298, 0.207, 0.208],
        [0.187, 0.286, 0.173],
        [-0.158, 0.189, 0.264],
        [-0.184, -0.271, -0.473],
    ],
    dtype=np.float32,
)


def _latents_to_jpeg_data_url(latents: torch.Tensor, target_w: int, target_h: int) -> str:
    """Decode SD 1.x latents to a fast preview JPEG via linear RGB projection."""
    with torch.no_grad():
        lat = latents[0].detach().float().cpu().numpy()  # (4, h, w)
        rgb = np.einsum("chw,cd->hwd", lat, _LATENT_TO_RGB)
        rgb = np.clip((rgb + 1.0) * 0.5, 0.0, 1.0)
        img = Image.fromarray((rgb * 255.0).round().astype(np.uint8), mode="RGB")
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=76)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _pil_to_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _is_repo_cached(repo_id: str) -> bool:
    """Check local Hugging Face Hub cache without making any network call."""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    folder = cache_dir / f"models--{repo_id.replace('/', '--')}"
    if not folder.exists():
        return False
    snapshots = folder / "snapshots"
    if not snapshots.exists():
        return False
    for snap in snapshots.iterdir():
        if (snap / "model_index.json").exists():
            return True
    return False


class StableDiffusionRunner:
    """Lazy-loading manager for CompVis SD v1.1 and v1.4 pipelines on MPS."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._active_id: Optional[str] = None
        self._txt2img_pipe = None
        self._img2img_pipe = None
        self._load_lock = threading.Lock()

    def weights_status(self, model_id: str) -> Dict:
        meta = SD_MODELS[model_id]
        return {
            "id": model_id,
            "name": meta["name"],
            "year": meta["year"],
            "date": meta["date"],
            "checkpoint": meta["repo_id"],
            "cached": _is_repo_cached(meta["repo_id"]),
            "loaded": self._active_id == model_id and self._txt2img_pipe is not None,
        }

    def ensure_loaded(self, model_id: str) -> None:
        if model_id not in SD_MODELS:
            raise ValueError(f"Unknown Stable Diffusion model id: {model_id}")
        if self._active_id == model_id and self._txt2img_pipe is not None:
            return

        with self._load_lock:
            if self._active_id == model_id and self._txt2img_pipe is not None:
                return

            # Release previously loaded SD pipeline to keep RAM tidy
            if self._txt2img_pipe is not None:
                self._txt2img_pipe = None
                self._img2img_pipe = None
                self._active_id = None
                if self.device.type == "mps":
                    torch.mps.empty_cache()

            from diffusers import (
                StableDiffusionImg2ImgPipeline,
                StableDiffusionPipeline,
            )

            repo_id = SD_MODELS[model_id]["repo_id"]
            local_only = _is_repo_cached(repo_id)

            # Fail fast if uncached and Hugging Face is unreachable on this network
            if not local_only:
                import httpx

                flag = "sd11" if model_id == "sd-v1-1" else "sd14"
                try:
                    resp = httpx.head(
                        f"https://huggingface.co/api/models/{repo_id}",
                        follow_redirects=True,
                        timeout=4.0,
                    )
                    if resp.status_code >= 500:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                except Exception as exc:
                    raise RuntimeError(
                        f"{SD_MODELS[model_id]['name']} is not downloaded yet and "
                        f"huggingface.co is unreachable on this Mac's network ({exc}). "
                        f"Use VQGAN + CLIP (already cached & ready), or once DNS resolves "
                        f"huggingface.co run: backend/.venv/bin/python backend/download_models.py --{flag}"
                    ) from exc

            try:
                pipe = StableDiffusionPipeline.from_pretrained(
                    repo_id,
                    dtype=torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=local_only,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load {repo_id}. If Hugging Face is unreachable on this "
                    f"network, run `backend/.venv/bin/python backend/download_models.py "
                    f"--{'sd11' if model_id == 'sd-v1-1' else 'sd14'}` once DNS resolves "
                    f"huggingface.co. Underlying error: {exc}"
                ) from exc

            pipe.enable_attention_slicing()
            pipe = pipe.to(self.device)
            # Share exact weights/components between txt2img and img2img
            img2img_pipe = StableDiffusionImg2ImgPipeline(**pipe.components)
            img2img_pipe.enable_attention_slicing()

            self._txt2img_pipe = pipe
            self._img2img_pipe = img2img_pipe
            self._active_id = model_id

    def generate_stream(
        self,
        *,
        model_id: str,
        prompt: str,
        negative_prompt: str = "",
        mode: str = "txt2img",
        init_image: Optional[Image.Image] = None,
        width: int = 512,
        height: int = 512,
        steps: int = 25,
        guidance_scale: float = 7.5,
        strength: float = 0.72,
        seed: int = 42,
        preview_every: int = 3,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict]:
        """Run SD v1.1 or v1.4 inference, yielding SSE event dictionaries."""
        t0 = time.perf_counter()

        width = max(256, min(768, (int(width) // 64) * 64))
        height = max(256, min(768, (int(height) // 64) * 64))
        steps = max(5, min(100, int(steps)))
        guidance_scale = max(1.0, min(20.0, float(guidance_scale)))
        strength = max(0.05, min(1.0, float(strength)))

        meta = SD_MODELS[model_id]
        yield {
            "event": "status",
            "data": {
                "message": f"Loading {meta['name']} ({meta['repo_id']}) onto {self.device.type.upper()}...",
                "stage": "loading",
            },
        }
        self.ensure_loaded(model_id)

        assert self._txt2img_pipe is not None and self._img2img_pipe is not None

        # Use a queue to stream step previews from the synchronous diffusers call
        import queue

        q: queue.Queue = queue.Queue()
        result_holder: Dict = {}

        def callback_on_step_end(pipe, step_idx, timestep, callback_kwargs):
            if cancel_event is not None and cancel_event.is_set():
                pipe._interrupt = True
                return callback_kwargs
            step_num = step_idx + 1
            if step_num == 1 or step_num % preview_every == 0 or step_num == steps:
                latents = callback_kwargs.get("latents")
                if latents is not None:
                    q.put(
                        {
                            "event": "step",
                            "data": {
                                "step": step_num,
                                "total_steps": steps,
                                "loss": None,
                                "elapsed": round(time.perf_counter() - t0, 2),
                                "image": _latents_to_jpeg_data_url(
                                    latents, width, height
                                ),
                            },
                        }
                    )
            return callback_kwargs

        def worker():
            try:
                generator = torch.Generator(device="cpu").manual_seed(int(seed))
                neg = negative_prompt.strip() or None
                if mode == "img2img" and init_image is not None:
                    pipe = self._img2img_pipe
                    pipe._interrupt = False
                    prepared = prepare_init_image(init_image, width, height)
                    out = pipe(
                        prompt=prompt,
                        negative_prompt=neg,
                        image=prepared,
                        strength=strength,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        callback_on_step_end=callback_on_step_end,
                        callback_on_step_end_tensor_inputs=["latents"],
                    )
                else:
                    pipe = self._txt2img_pipe
                    pipe._interrupt = False
                    out = pipe(
                        prompt=prompt,
                        negative_prompt=neg,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        callback_on_step_end=callback_on_step_end,
                        callback_on_step_end_tensor_inputs=["latents"],
                    )
                result_holder["image"] = out.images[0]
            except Exception as exc:
                result_holder["error"] = exc
            finally:
                q.put(None)

        yield {
            "event": "status",
            "data": {
                "message": f"Denoising with {meta['name']} ({steps} steps, CFG {guidance_scale})...",
                "stage": "generating",
            },
        }

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        while True:
            item = q.get()
            if item is None:
                break
            yield item

        thread.join()

        if "error" in result_holder:
            raise result_holder["error"]

        cancelled = cancel_event is not None and cancel_event.is_set()
        final_img: Image.Image = result_holder["image"]

        yield {
            "event": "done",
            "data": {
                "model": model_id,
                "mode": mode,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": int(seed),
                "width": final_img.width,
                "height": final_img.height,
                "steps": steps,
                "total_steps": steps,
                "cancelled": cancelled,
                "loss": None,
                "elapsed": round(time.perf_counter() - t0, 2),
                "image": _pil_to_png_data_url(final_img),
            },
        }
