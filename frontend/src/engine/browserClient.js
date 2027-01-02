import {
  MODEL_PRESETS,
  extractiveSummarize,
  localSynonyms,
  normalizeModelPreset,
} from "./nlp.js";

const MODEL_PREF_KEY = "openquil-browser-model";
const OVERRIDE_REPO = (import.meta.env.VITE_HF_ONNX_REPO || "").trim();

function loadInitialPreset() {
  try {
    return normalizeModelPreset(localStorage.getItem(MODEL_PREF_KEY));
  } catch {
    return "v7";
  }
}

let activePreset = loadInitialPreset();
let worker = null;
let nextId = 1;
const pending = new Map();
const listeners = new Set();
const fileProgress = new Map();
let preloadStartedFor = null;

function activeModelId() {
  return OVERRIDE_REPO || MODEL_PRESETS[activePreset].repo;
}

let modelState = {
  phase: "idle", // "idle" | "loading" | "ready" | "error"
  progress: 0,
  file: "",
  error: "",
  preset: activePreset,
  cached: false,
};

function emit() {
  for (const fn of listeners) fn({ ...modelState });
}

async function checkCachedPreset(presetKey) {
  if (typeof caches === "undefined") return;
  try {
    const cache = await caches.open("transformers-cache");
    const keys = await cache.keys();
    const repo = OVERRIDE_REPO || MODEL_PRESETS[presetKey].repo;
    const hasEncoder = keys.some((r) => r.url.includes(repo) && r.url.includes("encoder_model_quantized.onnx"));
    const hasDecoder = keys.some((r) => r.url.includes(repo) && r.url.includes("decoder_model_merged_quantized.onnx"));
    if (presetKey === activePreset && modelState.phase === "idle") {
      modelState = { ...modelState, cached: hasEncoder && hasDecoder };
      emit();
    }
  } catch {
    // Cache Storage unavailable (e.g. restricted private window)
  }
}

checkCachedPreset(activePreset);

export function getBrowserModelState() {
  return { ...modelState };
}

export function subscribeBrowserModel(fn) {
  listeners.add(fn);
  fn({ ...modelState });
  return () => listeners.delete(fn);
}

export function setBrowserModelPreset(presetKey) {
  const next = normalizeModelPreset(presetKey);
  if (next === activePreset) return;
  activePreset = next;
  preloadStartedFor = null;
  fileProgress.clear();
  try {
    localStorage.setItem(MODEL_PREF_KEY, next);
  } catch {
    // ignore storage errors
  }
  modelState = {
    phase: "idle",
    progress: 0,
    file: "",
    error: "",
    preset: next,
    cached: false,
  };
  emit();
  checkCachedPreset(next);
}

function updateProgress(id, info) {
  if (!info) return;
  const entry = pending.get(id);
  if (entry && entry.preset !== activePreset) return;
  if (info.status === "running") {
    modelState = {
      ...modelState,
      phase: "ready",
      progress: 100,
      file: info.total ? `Sentence ${info.done + 1}/${info.total}` : "",
      preset: activePreset,
      cached: true,
    };
    emit();
    return;
  }
  if (info.status === "initiate" || info.status === "progress") {
    const key = info.file || "model";
    if (typeof info.loaded === "number" && typeof info.total === "number" && info.total > 0) {
      fileProgress.set(key, { loaded: info.loaded, total: info.total });
    } else if (typeof info.progress === "number") {
      fileProgress.set(key, { loaded: info.progress, total: 100 });
    }
    let loaded = 0;
    let total = 0;
    for (const v of fileProgress.values()) {
      loaded += v.loaded;
      total += v.total;
    }
    const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : modelState.progress;
    modelState = {
      ...modelState,
      phase: "loading",
      progress: pct,
      file: info.file ? info.file.split("/").pop() : MODEL_PRESETS[activePreset].label,
      error: "",
      preset: activePreset,
    };
    emit();
  } else if (info.status === "ready") {
    fileProgress.clear();
    modelState = { phase: "ready", progress: 100, file: "", error: "", preset: activePreset, cached: true };
    emit();
  }
}

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.addEventListener("message", (event) => {
    const { id, type, info, data, error } = event.data || {};
    if (type === "progress") {
      updateProgress(id, info);
      return;
    }
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    // Ignore stale updates if the user switched between Lite (v7) and Full (v9).
    const isCurrent = entry.preset === activePreset;
    if (type === "loaded") {
      if (isCurrent) {
        fileProgress.clear();
        modelState = { phase: "ready", progress: 100, file: "", error: "", preset: activePreset, cached: true };
        emit();
      }
      entry.resolve(data ?? true);
    } else if (type === "result") {
      if (isCurrent) {
        modelState = { phase: "ready", progress: 100, file: "", error: "", preset: activePreset, cached: true };
        emit();
      }
      entry.resolve(data);
    } else if (type === "error") {
      if (isCurrent && modelState.phase === "loading") {
        modelState = {
          phase: "error",
          progress: 0,
          file: "",
          error: error || "Model failed to load.",
          preset: activePreset,
          cached: modelState.cached,
        };
        emit();
      }
      entry.reject(new Error(error || "Browser inference failed."));
    }
  });
  worker.addEventListener("error", (err) => {
    const msg = err.message || "Browser worker crashed.";
    try {
      worker?.terminate();
    } catch {
      // ignore terminate errors
    }
    worker = null;
    preloadStartedFor = null;
    fileProgress.clear();
    modelState = { phase: "error", progress: 0, file: "", error: msg, preset: activePreset, cached: modelState.cached };
    emit();
    for (const [, entry] of pending) entry.reject(new Error(msg));
    pending.clear();
  });
  return worker;
}

function callWorker(type, payload) {
  const preset = activePreset;
  const modelId = activeModelId();
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject, preset });
    ensureWorker().postMessage({ id, type, payload: { ...payload, modelId } });
  });
}

export async function preloadBrowserModel() {
  if (modelState.phase === "ready") return true;
  if (modelState.phase !== "loading") {
    preloadStartedFor = activePreset;
    modelState = {
      phase: "loading",
      progress: 0,
      file: modelState.cached ? "Loading from cache…" : "Starting…",
      error: "",
      preset: activePreset,
      cached: modelState.cached,
    };
    emit();
  }
  return callWorker("load", {});
}

// Kick off model download silently once the user starts interacting with text.
export function triggerBackgroundPreload() {
  if (modelState.phase !== "idle" || preloadStartedFor === activePreset) return;
  preloadBrowserModel().catch(() => {});
}

let synDictPromise = null;
let synDictCache = null;

async function loadSynonymDictionary() {
  if (synDictCache) return synDictCache;
  if (synDictPromise) return synDictPromise;
  synDictPromise = fetch("/synonyms.json")
    .then((r) => (r.ok ? r.json() : {}))
    .then((data) => {
      synDictCache = data && typeof data === "object" ? data : {};
      return synDictCache;
    })
    .catch(() => {
      synDictPromise = null;
      return {};
    });
  return synDictPromise;
}

function wordLookupKeys(word) {
  const keys = [word];
  if (word.endsWith("ies") && word.length > 4) keys.push(`${word.slice(0, -3)}y`);
  if (word.endsWith("es") && word.length > 4) keys.push(word.slice(0, -2));
  if (word.endsWith("s") && word.length > 3) keys.push(word.slice(0, -1));
  if (word.endsWith("ed") && word.length > 4) {
    keys.push(word.slice(0, -2), word.slice(0, -1));
  }
  if (word.endsWith("ing") && word.length > 5) {
    keys.push(word.slice(0, -3), `${word.slice(0, -3)}e`);
  }
  return keys;
}

async function lookupOfflineSynonyms(word) {
  const key = (word || "").toLowerCase().replace(/^[^\p{L}]+|[^\p{L}]+$/gu, "");
  if (!key) return [];
  const dict = await loadSynonymDictionary();
  const candidates = wordLookupKeys(key);
  const fromWordNet = [];
  for (const k of candidates) {
    if (Object.hasOwn(dict, k) && Array.isArray(dict[k])) fromWordNet.push(...dict[k]);
    if (fromWordNet.length >= 6) break;
  }
  const fromMini = localSynonyms(key);
  const seen = new Set();
  const merged = [];
  for (const s of [...fromMini, ...fromWordNet]) {
    const clean = String(s || "").trim().toLowerCase();
    if (!clean || clean === key || seen.has(clean)) continue;
    seen.add(clean);
    merged.push(clean);
    if (merged.length >= 8) break;
  }
  return merged;
}

export async function browserPost(path, body) {
  if (path === "/summarize") {
    return extractiveSummarize(body.text, body.length, body.format);
  }
  if (path === "/synonyms") {
    const candidates = await lookupOfflineSynonyms(body.word);
    if (body.semantic_check && candidates.length > 1 && body.text) {
      const ranked = await callWorker("rank-synonyms", {
        text: body.text,
        word: body.word,
        candidates,
      });
      return { synonyms: ranked?.synonyms ?? candidates };
    }
    return { synonyms: candidates };
  }
  if (path === "/paraphrase") {
    return callWorker("paraphrase", body);
  }
  if (path === "/paraphrase-paragraph") {
    return callWorker("paraphrase-paragraph", body);
  }
  if (path === "/grammar") {
    return callWorker("grammar", body);
  }
  throw new Error(`Unsupported browser endpoint: ${path}`);
}
