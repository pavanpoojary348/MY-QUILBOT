import { extractiveSummarize, localSynonyms } from "./nlp.js";

export const BROWSER_MODEL_ID =
  import.meta.env.VITE_HF_ONNX_REPO || "powerkick/openquil-paraphraser-v8-onnx";

let worker = null;
let nextId = 1;
const pending = new Map();
const listeners = new Set();

let modelState = {
  phase: "idle", // "idle" | "loading" | "ready" | "error"
  progress: 0,
  file: "",
  error: "",
};

const fileProgress = new Map();

function emit() {
  for (const fn of listeners) fn({ ...modelState });
}

export function getBrowserModelState() {
  return { ...modelState };
}

export function subscribeBrowserModel(fn) {
  listeners.add(fn);
  fn({ ...modelState });
  return () => listeners.delete(fn);
}

function updateProgress(info) {
  if (!info) return;
  if (info.status === "running") {
    modelState = {
      ...modelState,
      phase: "ready",
      progress: 100,
      file: info.total ? `Sentence ${info.done + 1}/${info.total}` : "",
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
      phase: "loading",
      progress: pct,
      file: info.file ? info.file.split("/").pop() : "v8 model",
      error: "",
    };
    emit();
  } else if (info.status === "ready") {
    fileProgress.clear();
    modelState = { phase: "ready", progress: 100, file: "", error: "" };
    emit();
  }
}

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.addEventListener("message", (event) => {
    const { id, type, info, data, error } = event.data || {};
    if (type === "progress") {
      updateProgress(info);
      return;
    }
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    if (type === "loaded") {
      fileProgress.clear();
      modelState = { phase: "ready", progress: 100, file: "", error: "" };
      emit();
      entry.resolve(data ?? true);
    } else if (type === "result") {
      modelState = { phase: "ready", progress: 100, file: "", error: "" };
      emit();
      entry.resolve(data);
    } else if (type === "error") {
      if (modelState.phase === "loading") {
        modelState = { phase: "error", progress: 0, file: "", error: error || "Model failed to load." };
        emit();
      }
      entry.reject(new Error(error || "Browser inference failed."));
    }
  });
  worker.addEventListener("error", (err) => {
    const msg = err.message || "Browser worker crashed.";
    modelState = { phase: "error", progress: 0, file: "", error: msg };
    emit();
    for (const [, entry] of pending) entry.reject(new Error(msg));
    pending.clear();
  });
  return worker;
}

function callWorker(type, payload) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    ensureWorker().postMessage({ id, type, payload: { ...payload, modelId: BROWSER_MODEL_ID } });
  });
}

export async function preloadBrowserModel() {
  if (modelState.phase === "ready") return true;
  if (modelState.phase !== "loading") {
    modelState = { phase: "loading", progress: 0, file: "Starting…", error: "" };
    emit();
  }
  return callWorker("load", {});
}

export async function browserPost(path, body) {
  if (path === "/summarize") {
    return extractiveSummarize(body.text, body.length, body.format);
  }
  if (path === "/synonyms") {
    return { synonyms: localSynonyms(body.word) };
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
