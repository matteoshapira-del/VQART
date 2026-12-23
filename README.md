# VQART — Early AI Art Darkroom

A standalone web studio for experimenting with the original foundational AI image generators:

- **VQGAN + CLIP (2021)** — CompVis `vqgan_imagenet_f16_16384` + OpenAI CLIP `ViT-B/32`, optimizing a discrete codebook latent grid directly against Katherine Crowson's spherical distance CLIP loss. Supports classic `|`-delimited multi-prompts (`cathedral | neon rain:0.7 | blurry:-0.5`).
- **Stable Diffusion v1.1 (Aug 2022)** — `CompVis/stable-diffusion-v1-1`, the literal first Stable Diffusion checkpoint.
- **Stable Diffusion v1.4 (Aug 2022)** — `CompVis/stable-diffusion-v1-4`, the first widely released public checkpoint.

Both **Text → Image** and **Image → Image** are supported across every model, with live step-by-step streaming previews, an evolution timelapse scrubber, a built-in sketch canvas, before/after split comparison, and one-click **"Send to Img2Img"** chaining (e.g., draft in VQGAN, refine in SD v1.1!).

## Architecture

```
Browser (anywhere)
   │
   ▼
Vercel (matteoshapira-del/VQART)
   ├── public/   (zero-dependency standalone darkroom UI)
   └── api/      (streaming SSE proxy functions: /api/health, /api/generate, /api/cancel)
   │
   ▼  Cloudflare Tunnel (https://*.trycloudflare.com or named tunnel)
Your Mac (Apple Silicon MPS)
   └── backend/  (FastAPI + PyTorch 3.12 + pure-PyTorch VQGAN + OpenAI CLIP + Diffusers SD 1.x)
```

You can also open the exact same website locally at `http://127.0.0.1:8787` when running the Mac host.

## Quick Start (Local Mac Host)

1. **Make the launcher executable & install backend (one-time):**
   ```bash
   cd backend && uv venv --python 3.12 && uv sync && cd ..
   ```

2. **Download model weights:**
   ```bash
   # Authentic 2021 VQGAN ImageNet 16384 (HeiBox) + OpenAI CLIP ViT-B/32 (Azure CDN)
   backend/.venv/bin/python backend/download_models.py --vqgan --clip

   # Authentic 2022 Stable Diffusion v1.1 & v1.4 (Hugging Face Hub)
   backend/.venv/bin/python backend/download_models.py --sd11 --sd14
   ```

3. **Start the Mac inference host + Cloudflare Tunnel:**
   ```bash
   chmod +x start-mac-host.sh
   ./start-mac-host.sh
   ```
   This starts FastAPI on `http://127.0.0.1:8787` and prints a live `https://*.trycloudflare.com` tunnel URL.

## Connecting to Vercel

1. Import `https://github.com/matteoshapira-del/VQART` on Vercel (zero build step, zero npm dependencies!).
2. Connect your Mac host using either option:
   - **Option A — Instant Browser Connection (no redeploy):** Click the **Engine** status pill in the top-right corner of the Vercel site and paste your `https://*.trycloudflare.com` URL.
   - **Option B — Vercel Server Proxy:** In Vercel → Project Settings → Environment Variables, set `BACKEND_URL` to your tunnel URL (and optionally `BACKEND_SECRET` matching the same env var on your Mac) and redeploy.

## Optional Persistent Tunnel & Auth

```bash
export BACKEND_SECRET="your-random-secret"
export CLOUDFLARED_TUNNEL_TOKEN="your-cloudflare-named-tunnel-token"
./start-mac-host.sh
```

## Notes on Apple Silicon MPS

- All models run in `float32` on MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1` for numerical stability on legacy 2021–2022 checkpoints (avoiding fp16 NaN/black-image issues).
- The legacy SD 1.x safety checker is disabled to prevent frequent 2022 false-positive black squares on abstract artwork.
- Model weights (`backend/weights/`) and `backend/.venv/` are excluded from Git.
