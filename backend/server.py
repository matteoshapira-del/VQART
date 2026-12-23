"""VQART FastAPI Inference Server (Apple Silicon MPS / CPU).

Endpoints:
  GET  /api/health          -> Hardware & model readiness telemetry
  POST /api/generate        -> SSE stream of status, live step previews, final PNG
  POST /api/cancel/{job_id} -> Request immediate cancellation of a running job
  GET  /                    -> Serves the standalone VQART frontend from ../public
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import platform
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Dict, Literal, Optional

# Ensure unsupported MPS ops fall back safely to CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Allow running via `uvicorn server:app --app-dir backend`
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from models.stable_diffusion import SD_MODELS, StableDiffusionRunner
from models.vqgan_clip import VQGANClipRunner

PUBLIC_DIR = BACKEND_DIR.parent / "public"
BACKEND_SECRET = os.environ.get("BACKEND_SECRET", "").strip()


def _detect_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _detect_chip() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


DEVICE = _detect_device()
CHIP_NAME = _detect_chip()

vqgan_runner = VQGANClipRunner(DEVICE)
sd_runner = StableDiffusionRunner(DEVICE)

gpu_lock = asyncio.Lock()
active_jobs: Dict[str, threading.Event] = {}
jobs_lock = threading.Lock()


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if not BACKEND_SECRET:
        return
    if not x_api_key or x_api_key != BACKEND_SECRET:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class GenerateRequest(BaseModel):
    model: Literal["vqgan", "sd-v1-1", "sd-v1-4"] = "vqgan"
    mode: Literal["txt2img", "img2img"] = "txt2img"
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=1000)
    init_image: Optional[str] = None  # data URL or raw base64
    width: int = Field(default=384, ge=128, le=768)
    height: int = Field(default=384, ge=128, le=768)
    steps: int = Field(default=150, ge=5, le=600)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    # VQGAN+CLIP parameters
    step_size: float = Field(default=0.12, ge=0.01, le=0.5)
    cutn: int = Field(default=32, ge=4, le=64)
    cut_pow: float = Field(default=1.0, ge=0.2, le=2.5)
    init_weight: float = Field(default=0.5, ge=0.0, le=5.0)
    # Stable Diffusion parameters
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    strength: float = Field(default=0.72, ge=0.05, le=1.0)


def _decode_init_image(data: Optional[str]) -> Optional[Image.Image]:
    if not data:
        return None
    raw = data.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid init_image payload: {exc}"
        ) from exc


def _format_sse(event: str, payload: Dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")


app = FastAPI(title="VQART Inference Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> Dict:
    return {
        "status": "ok",
        "device": DEVICE.type,
        "chip": CHIP_NAME,
        "torch": torch.__version__,
        "auth_required": bool(BACKEND_SECRET),
        "busy": gpu_lock.locked(),
        "active_job_count": len(active_jobs),
        "models": {
            "vqgan": vqgan_runner.weights_status(),
            "sd-v1-1": sd_runner.weights_status("sd-v1-1"),
            "sd-v1-4": sd_runner.weights_status("sd-v1-4"),
        },
    }


@app.post("/api/cancel/{job_id}", dependencies=[Depends(verify_api_key)])
async def cancel_job(job_id: str) -> Dict:
    with jobs_lock:
        ev = active_jobs.get(job_id)
    if ev is None:
        return {"ok": False, "job_id": job_id, "message": "Job not found or already finished"}
    ev.set()
    return {"ok": True, "job_id": job_id, "message": "Cancellation requested"}


@app.post("/api/generate", dependencies=[Depends(verify_api_key)])
async def generate(req: GenerateRequest) -> StreamingResponse:
    init_img = _decode_init_image(req.init_image)
    if req.mode == "img2img" and init_img is None:
        raise HTTPException(
            status_code=400, detail="mode='img2img' requires an init_image"
        )

    job_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    with jobs_lock:
        active_jobs[job_id] = cancel_event

    async def event_stream():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def run_job():
            try:
                if req.model == "vqgan":
                    preview_every = 2 if req.steps <= 40 else 5 if req.steps <= 200 else 10
                    stream = vqgan_runner.generate_stream(
                        prompt=req.prompt,
                        mode=req.mode,
                        init_image=init_img,
                        width=req.width,
                        height=req.height,
                        steps=req.steps,
                        seed=req.seed,
                        step_size=req.step_size,
                        cutn=req.cutn,
                        cut_pow=req.cut_pow,
                        init_weight=req.init_weight if req.mode == "img2img" else 0.0,
                        preview_every=preview_every,
                        cancel_event=cancel_event,
                    )
                elif req.model in SD_MODELS:
                    stream = sd_runner.generate_stream(
                        model_id=req.model,
                        prompt=req.prompt,
                        negative_prompt=req.negative_prompt,
                        mode=req.mode,
                        init_image=init_img,
                        width=req.width,
                        height=req.height,
                        steps=req.steps,
                        guidance_scale=req.guidance_scale,
                        strength=req.strength,
                        seed=req.seed,
                        preview_every=3,
                        cancel_event=cancel_event,
                    )
                else:
                    raise ValueError(f"Unsupported model: {req.model}")

                for ev in stream:
                    ev["data"]["job_id"] = job_id
                    loop.call_soon_threadsafe(q.put_nowait, ev)
            except Exception as exc:
                loop.call_soon_threadsafe(
                    q.put_nowait,
                    {
                        "event": "error",
                        "data": {"job_id": job_id, "message": str(exc)},
                    },
                )
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        try:
            yield _format_sse(
                "status",
                {
                    "job_id": job_id,
                    "stage": "queued" if gpu_lock.locked() else "starting",
                    "message": (
                        "Queued behind another generation on your Mac..."
                        if gpu_lock.locked()
                        else f"Starting {req.model} on {DEVICE.type.upper()}..."
                    ),
                },
            )

            async with gpu_lock:
                worker = threading.Thread(target=run_job, daemon=True)
                worker.start()

                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        # Keep intermediate proxies/tunnels alive during long model loads
                        yield b": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    yield _format_sse(item["event"], item["data"])

                worker.join(timeout=2.0)
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            with jobs_lock:
                active_jobs.pop(job_id, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="static")
