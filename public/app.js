/* VQART — Standalone Zero-Dependency Frontend */

const MODEL_META = {
  vqgan: {
    name: "VQGAN + CLIP",
    era: "vqgan",
    badge: "2021 · Latent Optimization",
    note: "Esser et al. + OpenAI CLIP (Katherine Crowson loop). Optimizes a grid of discrete ImageNet codebook tokens step-by-step to maximize visual similarity to your prompt.",
    promptHint:
      'Tip: Use <code>|</code> to blend prompts and <code>:weight</code> (e.g. <code>blurry:-0.5</code>) — classic 2021 VQGAN syntax.',
    defaults: { resolution: "384", steps: 150, stepSize: 0.12, cutn: 32, initWeight: 0.5 },
    stepsRange: { min: 15, max: 400, step: 5, label: "Iterations" },
    presets: [
      { label: "Cathedral", prompt: "A stained glass cathedral floating above misty clouds | glowing amber light:0.8 | oil painting, surreal, hyperdetailed" },
      { label: "Cyber Venice", prompt: "Cyberpunk Venice canals at twilight | glowing lanterns reflecting on dark water:0.9 | greg rutkowski, artstation" },
      { label: "Botanical", prompt: "A surreal conservatory made of brass and jade | bioluminescent orchids | vintage botanical illustration" },
      { label: "Brutalist", prompt: "Infinite brutalist concrete library lit by a single golden shaft of sunlight | vaporwave atmosphere:0.6 | blurry:-0.5" },
    ],
  },
  "sd-v1-1": {
    name: "Stable Diffusion v1.1",
    era: "sd",
    badge: "Aug 2022 · First Release",
    note: "CompVis/stable-diffusion-v1-1 — the literal first Stable Diffusion checkpoint (237k steps at 256px, 194k at 512px). Raw, painterly, unmistakably 2022.",
    promptHint:
      "Tip: Early SD 1.x loves concise subject + medium + lighting cues (e.g. <code>35mm film photograph, golden hour</code>).",
    defaults: { resolution: "512", steps: 28, cfg: 7.5, strength: 0.72 },
    stepsRange: { min: 10, max: 60, step: 1, label: "Inference Steps" },
    presets: [
      { label: "Astronaut", prompt: "An astronaut riding a white horse across a misty desert at sunrise, oil painting, dramatic lighting" },
      { label: "Retro Lab", prompt: "A cozy 1970s analog synthesizer laboratory filled with warm amber vacuum tubes and houseplants, 35mm film" },
      { label: "Floating Isle", prompt: "A tiny lighthouse on a floating island of mossy stone above the clouds, studio ghibli style, painterly" },
      { label: "Glass Forest", prompt: "A quiet pine forest sculpted from translucent emerald glass, morning fog, soft volumetric rays" },
    ],
  },
  "sd-v1-4": {
    name: "Stable Diffusion v1.4",
    era: "sd",
    badge: "Aug 2022 · Public Classic",
    note: "CompVis/stable-diffusion-v1-4 — the first broadly released public checkpoint (225k additional aesthetic steps at 512px on LAION-Aesthetics).",
    promptHint:
      "Tip: Try classic 2022 modifiers like <code>oil on canvas</code>, <code>volumetric lighting</code>, or <code>editorial photography</code>.",
    defaults: { resolution: "512", steps: 25, cfg: 7.5, strength: 0.72 },
    stepsRange: { min: 10, max: 60, step: 1, label: "Inference Steps" },
    presets: [
      { label: "Clockwork", prompt: "Intricate clockwork owl perched on antique leather books, candlelight, oil painting, museum quality" },
      { label: "Desert Train", prompt: "A sleek chrome train crossing glowing salt flats under the Milky Way, cinematic wide shot, 35mm" },
      { label: "Bauhaus Villa", prompt: "Minimalist Bauhaus glass villa beside a turquoise alpine lake, crisp morning sunlight, architectural photography" },
      { label: "Neon Ramen", prompt: "Rainy Tokyo alley ramen stall glowing with warm paper lanterns, wet cobblestones, moody cinema still" },
    ],
  },
};

const STORAGE_KEYS = {
  backendUrl: "vqart_backend_url",
  apiKey: "vqart_api_key",
};

const state = {
  model: "vqgan",
  mode: "txt2img",
  initTab: "upload",
  initImageDataUrl: null,
  activeJobId: null,
  abortController: null,
  isGenerating: false,
  frames: [], // { step, total, loss, image }
  finalRecord: null,
  compareEnabled: false,
  timelapseTimer: null,
  timerInterval: null,
  genStartTime: 0,
  brushColor: "#f4e6c8",
  drawing: false,
  lastHealth: null,
};

// DOM refs
const $ = (id) => document.getElementById(id);
const els = {
  enginePill: $("enginePill"),
  engineDot: $("engineDot"),
  engineLabel: $("engineLabel"),
  eraBadge: $("eraBadge"),
  historyNote: $("historyNote"),
  promptInput: $("promptInput"),
  promptHint: $("promptHint"),
  presetChips: $("presetChips"),
  surpriseBtn: $("surpriseBtn"),
  negativePromptSection: $("negativePromptSection"),
  negativePromptInput: $("negativePromptInput"),
  initImageSection: $("initImageSection"),
  initUploadPane: $("initUploadPane"),
  initSketchPane: $("initSketchPane"),
  dropzone: $("dropzone"),
  fileInput: $("fileInput"),
  initPreviewImg: $("initPreviewImg"),
  dropzoneEmpty: $("dropzoneEmpty"),
  clearInitBtn: $("clearInitBtn"),
  openSketchFromUpload: $("openSketchFromUpload"),
  sketchCanvas: $("sketchCanvas"),
  brushSize: $("brushSize"),
  clearSketchBtn: $("clearSketchBtn"),
  resolutionSelect: $("resolutionSelect"),
  resolutionVal: $("resolutionVal"),
  stepsLabel: $("stepsLabel"),
  stepsRange: $("stepsRange"),
  stepsVal: $("stepsVal"),
  vqganControls: $("vqganControls"),
  stepSizeRange: $("stepSizeRange"),
  stepSizeVal: $("stepSizeVal"),
  cutnRange: $("cutnRange"),
  cutnVal: $("cutnVal"),
  initWeightRow: $("initWeightRow"),
  initWeightRange: $("initWeightRange"),
  initWeightVal: $("initWeightVal"),
  sdControls: $("sdControls"),
  cfgRange: $("cfgRange"),
  cfgVal: $("cfgVal"),
  strengthRow: $("strengthRow"),
  strengthRange: $("strengthRange"),
  strengthVal: $("strengthVal"),
  seedInput: $("seedInput"),
  randomSeedBtn: $("randomSeedBtn"),
  resetParamsBtn: $("resetParamsBtn"),
  generateBtn: $("generateBtn"),
  cancelBtn: $("cancelBtn"),
  stageEmpty: $("stageEmpty"),
  canvasViewport: $("canvasViewport"),
  stageImage: $("stageImage"),
  stageHud: $("stageHud"),
  stageStatusText: $("stageStatusText"),
  stageTimer: $("stageTimer"),
  progressFill: $("progressFill"),
  telemetryStep: $("telemetryStep"),
  telemetryLoss: $("telemetryLoss"),
  telemetrySeed: $("telemetrySeed"),
  compareLayer: $("compareLayer"),
  compareBeforeImg: $("compareBeforeImg"),
  compareHandle: $("compareHandle"),
  compareRange: $("compareRange"),
  compareToggleBtn: $("compareToggleBtn"),
  sendToImg2ImgBtn: $("sendToImg2ImgBtn"),
  copyRecipeBtn: $("copyRecipeBtn"),
  downloadBtn: $("downloadBtn"),
  timelapseBar: $("timelapseBar"),
  timelapsePlayBtn: $("timelapsePlayBtn"),
  timelapseRange: $("timelapseRange"),
  timelapseLabel: $("timelapseLabel"),
  filmstrip: $("filmstrip"),
  archiveCount: $("archiveCount"),
  clearArchiveBtn: $("clearArchiveBtn"),
  engineModal: $("engineModal"),
  diagStatus: $("diagStatus"),
  diagDevice: $("diagDevice"),
  diagVqgan: $("diagVqgan"),
  diagSd11: $("diagSd11"),
  diagSd14: $("diagSd14"),
  backendUrlInput: $("backendUrlInput"),
  apiKeyInput: $("apiKeyInput"),
  saveEndpointBtn: $("saveEndpointBtn"),
  resetEndpointBtn: $("resetEndpointBtn"),
  copyStartCmdBtn: $("copyStartCmdBtn"),
  toast: $("toast"),
};

// ---------------- Endpoint Helper ----------------
function getBackendOverride() {
  return (localStorage.getItem(STORAGE_KEYS.backendUrl) || "").trim().replace(/\/+$/, "");
}

function getApiKey() {
  return (localStorage.getItem(STORAGE_KEYS.apiKey) || "").trim();
}

function buildApiUrl(path) {
  const override = getBackendOverride();
  return override ? `${override}${path}` : path;
}

function buildHeaders(extra = {}) {
  const h = { ...extra };
  const key = getApiKey();
  if (key) h["X-API-Key"] = key;
  return h;
}

// ---------------- Toast ----------------
let toastTimer = null;
function showToast(msg, duration = 3000) {
  els.toast.textContent = msg;
  els.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.add("hidden"), duration);
}

// ---------------- IndexedDB Archive ----------------
const DB_NAME = "vqart_archive_db";
const STORE_NAME = "generations";

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function saveRecord(record) {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    await renderArchive();
  } catch (err) {
    console.warn("Archive save skipped:", err);
  }
}

async function loadRecords() {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const items = (req.result || []).sort((a, b) => b.createdAt - a.createdAt);
        resolve(items.slice(0, 40));
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

async function clearRecords() {
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
  });
  await renderArchive();
}

async function renderArchive() {
  const items = await loadRecords();
  els.archiveCount.textContent = `(${items.length})`;
  els.clearArchiveBtn.classList.toggle("hidden", items.length === 0);

  if (items.length === 0) {
    els.filmstrip.innerHTML =
      '<div class="filmstrip-empty">Generated images are saved locally in your browser.</div>';
    return;
  }

  els.filmstrip.innerHTML = "";
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thumb-card";
    btn.title = `${item.model} · ${item.prompt}`;
    const img = document.createElement("img");
    img.src = item.image;
    img.alt = item.prompt.slice(0, 60);
    const meta = document.createElement("div");
    meta.className = "thumb-meta";
    meta.textContent = `${item.model === "vqgan" ? "VQGAN" : item.model.toUpperCase()} · #${item.seed}`;
    btn.append(img, meta);
    btn.addEventListener("click", () => restoreRecord(item));
    els.filmstrip.appendChild(btn);
  }
}

function restoreRecord(item) {
  stopTimelapse();
  state.finalRecord = item;
  state.frames = [{ step: item.steps || 0, total: item.totalSteps || item.steps || 0, loss: item.loss, image: item.image }];
  showStageImage(item.image);
  setTelemetry(item.steps, item.totalSteps || item.steps, item.loss, item.seed);
  els.progressFill.style.width = "100%";
  els.timelapseBar.classList.add("hidden");
  enableResultActions(true, Boolean(item.initImage));
  if (item.initImage) {
    els.compareBeforeImg.src = item.initImage;
  }
  els.promptInput.value = item.prompt;
  if (item.seed != null) els.seedInput.value = String(item.seed);
  if (MODEL_META[item.model]) setModel(item.model, false);
  showToast("Restored from filmstrip archive");
}

// ---------------- Model & Mode UI ----------------
function setModel(modelId, applyDefaults = true) {
  state.model = modelId;
  const meta = MODEL_META[modelId];
  document.documentElement.dataset.era = meta.era;

  document.querySelectorAll(".model-card").forEach((el) => {
    const active = el.dataset.model === modelId;
    el.classList.toggle("active", active);
    el.setAttribute("aria-checked", String(active));
  });

  els.eraBadge.textContent = meta.badge;
  els.historyNote.textContent = meta.note;
  els.promptHint.innerHTML = meta.promptHint;

  const isVqgan = modelId === "vqgan";
  els.vqganControls.classList.toggle("hidden", !isVqgan);
  els.sdControls.classList.toggle("hidden", isVqgan);
  els.negativePromptSection.classList.toggle("hidden", isVqgan);

  els.stepsLabel.textContent = meta.stepsRange.label;
  els.stepsRange.min = String(meta.stepsRange.min);
  els.stepsRange.max = String(meta.stepsRange.max);
  els.stepsRange.step = String(meta.stepsRange.step);

  if (applyDefaults) {
    els.resolutionSelect.value = meta.defaults.resolution;
    els.stepsRange.value = String(meta.defaults.steps);
    if (isVqgan) {
      els.stepSizeRange.value = String(meta.defaults.stepSize);
      els.cutnRange.value = String(meta.defaults.cutn);
      els.initWeightRange.value = String(meta.defaults.initWeight);
    } else {
      els.cfgRange.value = String(meta.defaults.cfg);
      els.strengthRange.value = String(meta.defaults.strength);
    }
    syncParamLabels();
  } else {
    syncParamLabels();
  }

  renderPresets(meta.presets);
  updateImg2ImgVisibility();
}

function renderPresets(presets) {
  els.presetChips.innerHTML = "";
  for (const p of presets) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip-btn";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      els.promptInput.value = p.prompt;
      els.promptInput.focus();
    });
    els.presetChips.appendChild(b);
  }
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".seg-btn").forEach((el) => {
    const active = el.dataset.mode === mode;
    el.classList.toggle("active", active);
    el.setAttribute("aria-selected", String(active));
  });
  updateImg2ImgVisibility();
}

function updateImg2ImgVisibility() {
  const isImg = state.mode === "img2img";
  els.initImageSection.classList.toggle("hidden", !isImg);
  els.initWeightRow.classList.toggle("hidden", !isImg || state.model !== "vqgan");
  els.strengthRow.classList.toggle("hidden", !isImg || state.model === "vqgan");
}

function setInitTab(tab) {
  state.initTab = tab;
  document.querySelectorAll(".mini-tab").forEach((el) => {
    el.classList.toggle("active", el.dataset.initTab === tab);
  });
  els.initUploadPane.classList.toggle("hidden", tab !== "upload");
  els.initSketchPane.classList.toggle("hidden", tab !== "sketch");
}

function syncParamLabels() {
  const r = els.resolutionSelect.value;
  els.resolutionVal.textContent = `${r} × ${r}`;
  els.stepsVal.textContent = els.stepsRange.value;
  els.stepSizeVal.textContent = Number(els.stepSizeRange.value).toFixed(2);
  els.cutnVal.textContent = els.cutnRange.value;
  els.initWeightVal.textContent = Number(els.initWeightRange.value).toFixed(2);
  els.cfgVal.textContent = Number(els.cfgRange.value).toFixed(1);
  els.strengthVal.textContent = Number(els.strengthRange.value).toFixed(2);
}

// ---------------- Sketch Canvas ----------------
const sketchCtx = els.sketchCanvas.getContext("2d");

function drawStarter(kind) {
  const w = els.sketchCanvas.width;
  const h = els.sketchCanvas.height;
  sketchCtx.clearRect(0, 0, w, h);

  if (kind === "horizon") {
    const sky = sketchCtx.createLinearGradient(0, 0, 0, h * 0.62);
    sky.addColorStop(0, "#1d2742");
    sky.addColorStop(1, "#e8a849");
    sketchCtx.fillStyle = sky;
    sketchCtx.fillRect(0, 0, w, h * 0.62);

    sketchCtx.fillStyle = "#fff1cf";
    sketchCtx.beginPath();
    sketchCtx.arc(w * 0.5, h * 0.52, w * 0.14, 0, Math.PI * 2);
    sketchCtx.fill();

    const water = sketchCtx.createLinearGradient(0, h * 0.62, 0, h);
    water.addColorStop(0, "#4f4656");
    water.addColorStop(1, "#11131b");
    sketchCtx.fillStyle = water;
    sketchCtx.fillRect(0, h * 0.62, w, h * 0.38);
  } else if (kind === "silhouette") {
    const bg = sketchCtx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#58b4e8");
    bg.addColorStop(0.55, "#e8c488");
    bg.addColorStop(1, "#d95f43");
    sketchCtx.fillStyle = bg;
    sketchCtx.fillRect(0, 0, w, h);

    sketchCtx.fillStyle = "#16161d";
    sketchCtx.beginPath();
    sketchCtx.moveTo(0, h);
    sketchCtx.lineTo(0, h * 0.72);
    sketchCtx.quadraticCurveTo(w * 0.28, h * 0.42, w * 0.56, h * 0.68);
    sketchCtx.quadraticCurveTo(w * 0.8, h * 0.48, w, h * 0.7);
    sketchCtx.lineTo(w, h);
    sketchCtx.closePath();
    sketchCtx.fill();

    sketchCtx.beginPath();
    sketchCtx.arc(w * 0.5, h * 0.45, w * 0.06, 0, Math.PI * 2);
    sketchCtx.fill();
    sketchCtx.fillRect(w * 0.47, h * 0.51, w * 0.06, h * 0.2);
  } else if (kind === "portal") {
    sketchCtx.fillStyle = "#101218";
    sketchCtx.fillRect(0, 0, w, h);
    const glow = sketchCtx.createRadialGradient(w * 0.5, h * 0.48, 12, w * 0.5, h * 0.48, w * 0.42);
    glow.addColorStop(0, "#fff2cc");
    glow.addColorStop(0.35, "#e8a849");
    glow.addColorStop(0.65, "#2b5d7a");
    glow.addColorStop(1, "#101218");
    sketchCtx.fillStyle = glow;
    sketchCtx.fillRect(0, 0, w, h);

    sketchCtx.strokeStyle = "#1b1c24";
    sketchCtx.lineWidth = 28;
    sketchCtx.beginPath();
    sketchCtx.arc(w * 0.5, h * 0.48, w * 0.28, 0, Math.PI * 2);
    sketchCtx.stroke();
  } else {
    sketchCtx.fillStyle = "#141418";
    sketchCtx.fillRect(0, 0, w, h);
  }
}

function getCanvasPoint(e) {
  const rect = els.sketchCanvas.getBoundingClientRect();
  const scaleX = els.sketchCanvas.width / rect.width;
  const scaleY = els.sketchCanvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
  };
}

els.sketchCanvas.addEventListener("pointerdown", (e) => {
  state.drawing = true;
  els.sketchCanvas.setPointerCapture(e.pointerId);
  const p = getCanvasPoint(e);
  sketchCtx.beginPath();
  sketchCtx.moveTo(p.x, p.y);
  sketchCtx.fillStyle = state.brushColor;
  sketchCtx.arc(p.x, p.y, Number(els.brushSize.value) / 2, 0, Math.PI * 2);
  sketchCtx.fill();
});

els.sketchCanvas.addEventListener("pointermove", (e) => {
  if (!state.drawing) return;
  const p = getCanvasPoint(e);
  sketchCtx.lineTo(p.x, p.y);
  sketchCtx.strokeStyle = state.brushColor;
  sketchCtx.lineWidth = Number(els.brushSize.value);
  sketchCtx.lineCap = "round";
  sketchCtx.lineJoin = "round";
  sketchCtx.stroke();
  sketchCtx.beginPath();
  sketchCtx.moveTo(p.x, p.y);
});

els.sketchCanvas.addEventListener("pointerup", () => {
  state.drawing = false;
  sketchCtx.beginPath();
});

// ---------------- Upload Init Image ----------------
function setUploadedInitImage(dataUrl) {
  state.initImageDataUrl = dataUrl;
  if (dataUrl) {
    els.initPreviewImg.src = dataUrl;
    els.initPreviewImg.classList.remove("hidden");
    els.dropzoneEmpty.classList.add("hidden");
  } else {
    els.initPreviewImg.removeAttribute("src");
    els.initPreviewImg.classList.add("hidden");
    els.dropzoneEmpty.classList.remove("hidden");
  }
}

function handleImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showToast("Please select a valid image file.");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => setUploadedInitImage(reader.result);
  reader.readAsDataURL(file);
}

// ---------------- Stage & Timelapse ----------------
function showStageImage(src) {
  els.stageEmpty.classList.add("hidden");
  els.canvasViewport.classList.remove("hidden");
  els.stageImage.src = src;
}

function setTelemetry(step, total, loss, seed) {
  els.telemetryStep.textContent = `STEP ${step ?? "—"} / ${total ?? "—"}`;
  els.telemetryLoss.textContent = loss != null ? `LOSS ${Number(loss).toFixed(3)}` : "LOSS —";
  els.telemetrySeed.textContent = `SEED ${seed ?? "—"}`;
}

function enableResultActions(enabled, canCompare) {
  els.sendToImg2ImgBtn.disabled = !enabled;
  els.copyRecipeBtn.disabled = !enabled;
  els.downloadBtn.disabled = !enabled;
  els.compareToggleBtn.classList.toggle("hidden", !canCompare);
  if (!canCompare) {
    state.compareEnabled = false;
    els.compareLayer.classList.add("hidden");
    els.compareToggleBtn.classList.remove("active");
  }
}

function updateCompareSlider(val) {
  const pct = Number(val);
  els.compareBeforeImg.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  els.compareHandle.style.left = `${pct}%`;
}

function updateTimelapseUI() {
  if (state.frames.length < 2) {
    els.timelapseBar.classList.add("hidden");
    return;
  }
  els.timelapseBar.classList.remove("hidden");
  els.timelapseRange.max = String(state.frames.length - 1);
  els.timelapseRange.value = String(state.frames.length - 1);
  const last = state.frames[state.frames.length - 1];
  els.timelapseLabel.textContent = `Step ${last.step} (${state.frames.length})`;
}

function stopTimelapse() {
  if (state.timelapseTimer) {
    clearInterval(state.timelapseTimer);
    state.timelapseTimer = null;
  }
  els.timelapsePlayBtn.textContent = "▶";
}

function toggleTimelapse() {
  if (state.timelapseTimer) {
    stopTimelapse();
    return;
  }
  if (state.frames.length < 2) return;
  let idx = Number(els.timelapseRange.value);
  if (idx >= state.frames.length - 1) idx = 0;
  els.timelapsePlayBtn.textContent = "❚❚";
  state.timelapseTimer = setInterval(() => {
    const f = state.frames[idx];
    if (f) {
      els.timelapseRange.value = String(idx);
      showStageImage(f.image);
      els.timelapseLabel.textContent = `Step ${f.step} (${idx + 1}/${state.frames.length})`;
    }
    idx += 1;
    if (idx >= state.frames.length) stopTimelapse();
  }, 140);
}

// ---------------- Health Check ----------------
function formatModelStatus(m) {
  if (!m) return "—";
  if (m.loaded) return "Loaded (Ready)";
  if (m.cached) return "Cached on disk";
  return "Not downloaded";
}

function updateModelBadges(models) {
  document.querySelectorAll("[data-model-status]").forEach((badge) => {
    const id = badge.dataset.modelStatus;
    const m = models?.[id];
    if (!m) {
      badge.classList.add("hidden");
      return;
    }
    badge.classList.remove("hidden", "ready", "missing");
    if (m.loaded) {
      badge.textContent = "Loaded";
      badge.classList.add("ready");
    } else if (m.cached) {
      badge.textContent = "Ready";
      badge.classList.add("ready");
    } else {
      badge.textContent = "Not cached";
      badge.classList.add("missing");
    }
  });
}

async function checkHealth() {
  try {
    const res = await fetch(buildApiUrl("/api/health"), {
      headers: buildHeaders(),
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    state.lastHealth = data;
    els.engineDot.className = "status-dot online";
    const devLabel = data.device ? data.device.toUpperCase() : "READY";
    els.engineLabel.textContent = data.busy ? `${devLabel} · Busy` : `${devLabel} · Online`;
    els.diagStatus.textContent = data.busy ? "Connected (Generating)" : "Connected";
    els.diagStatus.style.color = "var(--ok)";
    els.diagDevice.textContent = `${devLabel} (${data.chip || "local"})`;
    els.diagVqgan.textContent = formatModelStatus(data.models?.vqgan);
    els.diagSd11.textContent = formatModelStatus(data.models?.["sd-v1-1"]);
    els.diagSd14.textContent = formatModelStatus(data.models?.["sd-v1-4"]);
    updateModelBadges(data.models);
  } catch (err) {
    state.lastHealth = null;
    els.engineDot.className = "status-dot offline";
    els.engineLabel.textContent = "Mac offline";
    els.diagStatus.textContent = err.message || "Unreachable";
    els.diagStatus.style.color = "var(--err)";
    els.diagDevice.textContent = "—";
    els.diagVqgan.textContent = "—";
    els.diagSd11.textContent = "—";
    els.diagSd14.textContent = "—";
    updateModelBadges(null);
  }
}

// ---------------- Generation via SSE ----------------
function parseSseChunk(buffer, onEvent) {
  const parts = buffer.split("\n\n");
  const remainder = parts.pop() || "";
  for (const block of parts) {
    if (!block.trim() || block.startsWith(":")) continue;
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length > 0) {
      try {
        onEvent(eventName, JSON.parse(dataLines.join("\n")));
      } catch (e) {
        console.warn("Malformed SSE JSON:", e);
      }
    }
  }
  return remainder;
}

async function startGeneration() {
  if (state.isGenerating) return;
  const prompt = els.promptInput.value.trim();
  if (!prompt) {
    showToast("Enter a prompt first.");
    els.promptInput.focus();
    return;
  }

  let initImage = null;
  if (state.mode === "img2img") {
    if (state.initTab === "sketch") {
      initImage = els.sketchCanvas.toDataURL("image/png");
    } else {
      initImage = state.initImageDataUrl;
    }
    if (!initImage) {
      showToast("Upload or sketch a starting image for Image → Image mode.");
      return;
    }
  }

  stopTimelapse();
  state.isGenerating = true;
  state.frames = [];
  state.activeJobId = null;
  state.abortController = new AbortController();
  state.genStartTime = performance.now();

  els.generateBtn.disabled = true;
  els.generateBtn.querySelector(".btn-label").textContent = "Generating…";
  els.cancelBtn.classList.remove("hidden");
  els.stageHud.classList.remove("hidden");
  els.stageStatusText.textContent = "Connecting to inference engine…";
  els.progressFill.style.width = "2%";
  els.timelapseBar.classList.add("hidden");
  enableResultActions(false, false);

  if (initImage) {
    els.compareBeforeImg.src = initImage;
  }

  els.timerInterval = setInterval(() => {
    const s = (performance.now() - state.genStartTime) / 1000;
    els.stageTimer.textContent = `${s.toFixed(1)}s`;
  }, 100);

  const resVal = Number(els.resolutionSelect.value);
  const seedVal = Number(els.seedInput.value) || 42;
  const payload = {
    model: state.model,
    mode: state.mode,
    prompt,
    negative_prompt: els.negativePromptInput.value.trim(),
    init_image: initImage,
    width: resVal,
    height: resVal,
    steps: Number(els.stepsRange.value),
    seed: seedVal,
    step_size: Number(els.stepSizeRange.value),
    cutn: Number(els.cutnRange.value),
    init_weight: Number(els.initWeightRange.value),
    guidance_scale: Number(els.cfgRange.value),
    strength: Number(els.strengthRange.value),
  };

  setTelemetry(0, payload.steps, null, seedVal);

  try {
    const response = await fetch(buildApiUrl("/api/generate"), {
      method: "POST",
      headers: buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
      signal: state.abortController.signal,
    });

    if (!response.ok || !response.body) {
      let msg = `Request failed (HTTP ${response.status})`;
      try {
        const errJson = await response.json();
        msg = errJson.detail || errJson.error || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEvent = (event, data) => {
      if (data.job_id) state.activeJobId = data.job_id;
      if (event === "status") {
        els.stageStatusText.textContent = data.message || "Working…";
      } else if (event === "step") {
        const pct = Math.max(2, Math.round((data.step / Math.max(1, data.total_steps)) * 100));
        els.progressFill.style.width = `${pct}%`;
        els.stageStatusText.textContent = `Developing step ${data.step} of ${data.total_steps}`;
        showStageImage(data.image);
        setTelemetry(data.step, data.total_steps, data.loss, seedVal);
        state.frames.push({
          step: data.step,
          total: data.total_steps,
          loss: data.loss,
          image: data.image,
        });
      } else if (event === "done") {
        els.progressFill.style.width = "100%";
        showStageImage(data.image);
        setTelemetry(data.steps, data.total_steps, data.loss, data.seed);
        state.frames.push({
          step: data.steps,
          total: data.total_steps,
          loss: data.loss,
          image: data.image,
        });
        const record = {
          id: `${Date.now()}-${data.seed}`,
          createdAt: Date.now(),
          model: data.model,
          mode: data.mode,
          prompt: data.prompt,
          negativePrompt: data.negative_prompt || "",
          seed: data.seed,
          width: data.width,
          height: data.height,
          steps: data.steps,
          totalSteps: data.total_steps,
          loss: data.loss,
          elapsed: data.elapsed,
          image: data.image,
          initImage: initImage,
        };
        state.finalRecord = record;
        updateTimelapseUI();
        enableResultActions(true, Boolean(initImage));
        saveRecord(record);
        showToast(
          data.cancelled
            ? `Stopped at step ${data.steps}`
            : `Finished in ${data.elapsed}s (${data.width}×${data.height})`
        );
      } else if (event === "error") {
        throw new Error(data.message || "Generation error");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = parseSseChunk(buffer, handleEvent);
    }
    if (buffer.trim()) {
      parseSseChunk(buffer + "\n\n", handleEvent);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      showToast("Generation cancelled.");
    } else {
      console.error("Generation error:", err);
      const errMsg = err.message || "Failed to generate image.";
      showToast(errMsg, 8000);
      els.stageStatusText.textContent = errMsg;
      els.stageHud.classList.remove("hidden");
      if (state.frames.length > 0) {
        updateTimelapseUI();
        enableResultActions(true, Boolean(initImage));
      }
    }
  } finally {
    state.isGenerating = false;
    state.activeJobId = null;
    state.abortController = null;
    clearInterval(state.timerInterval);
    els.generateBtn.disabled = false;
    els.generateBtn.querySelector(".btn-label").textContent = "Generate";
    els.cancelBtn.classList.add("hidden");
    if (state.frames.length > 0) {
      els.stageHud.classList.add("hidden");
    }
  }
}

async function cancelGeneration() {
  if (!state.isGenerating) return;
  els.stageStatusText.textContent = "Stopping…";
  if (state.activeJobId) {
    fetch(buildApiUrl(`/api/cancel/${encodeURIComponent(state.activeJobId)}`), {
      method: "POST",
      headers: buildHeaders(),
    }).catch(() => {
      // Fallback for Vercel proxy query param route
      fetch(`/api/cancel?job_id=${encodeURIComponent(state.activeJobId)}`, {
        method: "POST",
      }).catch(() => {});
    });
  } else if (state.abortController) {
    state.abortController.abort();
  }
}

// ---------------- Event Bindings ----------------
function bindEvents() {
  document.querySelectorAll(".model-card").forEach((card) => {
    card.addEventListener("click", () => setModel(card.dataset.model, true));
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.querySelectorAll(".mini-tab").forEach((btn) => {
    btn.addEventListener("click", () => setInitTab(btn.dataset.initTab));
  });

  els.surpriseBtn.addEventListener("click", () => {
    const presets = MODEL_META[state.model].presets;
    const pick = presets[Math.floor(Math.random() * presets.length)];
    els.promptInput.value = pick.prompt;
  });

  // Params
  [
    els.resolutionSelect,
    els.stepsRange,
    els.stepSizeRange,
    els.cutnRange,
    els.initWeightRange,
    els.cfgRange,
    els.strengthRange,
  ].forEach((el) => el.addEventListener("input", syncParamLabels));

  els.randomSeedBtn.addEventListener("click", () => {
    els.seedInput.value = String(Math.floor(Math.random() * 99999999));
  });

  els.resetParamsBtn.addEventListener("click", () => setModel(state.model, true));

  // Upload & Dropzone
  els.fileInput.addEventListener("change", (e) => handleImageFile(e.target.files?.[0]));
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    handleImageFile(e.dataTransfer.files?.[0]);
  });
  els.clearInitBtn.addEventListener("click", () => {
    setUploadedInitImage(null);
    els.fileInput.value = "";
  });
  els.openSketchFromUpload.addEventListener("click", () => setInitTab("sketch"));

  // Sketch controls
  document.querySelectorAll(".swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      state.brushColor = sw.dataset.color;
      document.querySelectorAll(".swatch").forEach((s) => s.classList.remove("active"));
      sw.classList.add("active");
    });
  });
  document.querySelectorAll("[data-starter]").forEach((btn) => {
    btn.addEventListener("click", () => drawStarter(btn.dataset.starter));
  });
  els.clearSketchBtn.addEventListener("click", () => drawStarter("blank"));

  // Generate / Cancel
  els.generateBtn.addEventListener("click", startGeneration);
  els.cancelBtn.addEventListener("click", cancelGeneration);
  els.promptInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      startGeneration();
    }
  });

  // Result actions
  els.compareToggleBtn.addEventListener("click", () => {
    state.compareEnabled = !state.compareEnabled;
    els.compareLayer.classList.toggle("hidden", !state.compareEnabled);
    els.compareToggleBtn.classList.toggle("active", state.compareEnabled);
  });
  els.compareRange.addEventListener("input", (e) => updateCompareSlider(e.target.value));

  els.sendToImg2ImgBtn.addEventListener("click", () => {
    if (!state.finalRecord) return;
    setMode("img2img");
    setInitTab("upload");
    setUploadedInitImage(state.finalRecord.image);
    showToast("Loaded result as starting image!");
  });

  els.copyRecipeBtn.addEventListener("click", async () => {
    if (!state.finalRecord) return;
    const r = state.finalRecord;
    const text = `Model: ${r.model}\nMode: ${r.mode}\nPrompt: ${r.prompt}\nSeed: ${r.seed}\nSize: ${r.width}x${r.height}\nSteps: ${r.steps}`;
    try {
      await navigator.clipboard.writeText(text);
      showToast("Recipe copied to clipboard.");
    } catch {
      showToast("Could not access clipboard.");
    }
  });

  els.downloadBtn.addEventListener("click", () => {
    if (!state.finalRecord) return;
    const a = document.createElement("a");
    a.href = state.finalRecord.image;
    a.download = `vqart-${state.finalRecord.model}-${state.finalRecord.seed}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  });

  // Timelapse
  els.timelapsePlayBtn.addEventListener("click", toggleTimelapse);
  els.timelapseRange.addEventListener("input", (e) => {
    stopTimelapse();
    const idx = Number(e.target.value);
    const f = state.frames[idx];
    if (f) {
      showStageImage(f.image);
      els.timelapseLabel.textContent = `Step ${f.step} (${idx + 1}/${state.frames.length})`;
    }
  });

  // Archive
  els.clearArchiveBtn.addEventListener("click", async () => {
    await clearRecords();
    showToast("Cleared local filmstrip archive.");
  });

  // Engine Modal
  els.enginePill.addEventListener("click", () => {
    els.backendUrlInput.value = getBackendOverride();
    els.apiKeyInput.value = getApiKey();
    els.engineModal.showModal();
    checkHealth();
  });

  els.saveEndpointBtn.addEventListener("click", async () => {
    const url = els.backendUrlInput.value.trim().replace(/\/+$/, "");
    const key = els.apiKeyInput.value.trim();
    if (url) localStorage.setItem(STORAGE_KEYS.backendUrl, url);
    else localStorage.removeItem(STORAGE_KEYS.backendUrl);
    if (key) localStorage.setItem(STORAGE_KEYS.apiKey, key);
    else localStorage.removeItem(STORAGE_KEYS.apiKey);
    await checkHealth();
    showToast(url ? "Saved Mac tunnel URL." : "Reverted to default /api proxy.");
  });

  els.resetEndpointBtn.addEventListener("click", async () => {
    localStorage.removeItem(STORAGE_KEYS.backendUrl);
    localStorage.removeItem(STORAGE_KEYS.apiKey);
    els.backendUrlInput.value = "";
    els.apiKeyInput.value = "";
    await checkHealth();
    showToast("Using default /api proxy.");
  });

  els.copyStartCmdBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText("./start-mac-host.sh");
      showToast("Copied ./start-mac-host.sh");
    } catch {
      showToast("Copy failed.");
    }
  });
}

// ---------------- Boot ----------------
drawStarter("horizon");
setModel("vqgan", true);
setMode("txt2img");
updateCompareSlider(50);
bindEvents();
renderArchive();
checkHealth();
setInterval(checkHealth, 30000);
