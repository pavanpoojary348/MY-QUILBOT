<div align="center">

<img src="frontend/public/og-image.png" alt="OpenQuil — Free, Private AI Writing Studio" width="760" />

<br />

[![Live Demo](https://img.shields.io/badge/Live-openquil.vercel.app-4338ca?style=flat-square)](https://openquil.vercel.app/)
[![CI](https://img.shields.io/github/actions/workflow/status/pavanpoojary348/OpenQuil/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/pavanpoojary348/OpenQuil/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-312e81?style=flat-square)](LICENSE)
[![Hugging Face v8 ONNX](https://img.shields.io/badge/HF-paraphraser--v8--onnx-f97316?style=flat-square)](https://huggingface.co/powerkick/openquil-paraphraser-v8-onnx)
[![Hugging Face v7 Lite](https://img.shields.io/badge/HF-paraphraser--v7--onnx-6366f1?style=flat-square)](https://huggingface.co/powerkick/openquil-paraphraser-v7-onnx)

</div>

OpenQuil is an open-source writing studio inspired by QuillBot. Instead of paying for a cloud GPU server or wrapping a third-party LLM API, OpenQuil runs **custom fine-tuned T5 models directly inside the visitor's browser** using **Transformers.js + quantized ONNX (`QUInt8`)** — so it stays **100% free, serverless, and private** (your text never leaves your browser).

<div align="center">
  <img src="frontend/public/demo.gif" alt="OpenQuil live walkthrough — Paraphraser, Compare diff, WordNet synonyms, Grammar checker, Readability Coach, and dark mode" width="840" />
</div>

---

## Features

- **8 Paraphrase Modes:** `Standard`, `Fluency`, `Formal`, `Academic`, `Simple`, `Creative`, `Expand`, and `Shorten` — all powered by dedicated fine-tuned mode prefixes.
- **Lite / Full Model Toggle (In-Browser):**
  - **`v7 Lite` (~93 MB):** `google-t5/t5-small` (60M) — fast first visit, loads in ~1.8s once cached.
  - **`v8 Full` (~264 MB):** `google/flan-t5-base` (248M) — trained on 100% human-written public datasets.
  - Silently **preloads in the background** as soon as you start typing in Paraphraser or Grammar (and caches permanently in the browser).
- **Quality & Safety Guards:**
  - `introducesNewEntities()`, **`preservesNegation()`**, and **`preservesNumbers()`** protect names, numbers, dates, and polarity.
  - **Clause-aware chunking** splits dense 26+ word sentences on safe boundaries so facts stay intact.
  - **Optional Meaning check (`all-MiniLM-L6-v2` `q8`, `~22 MB`):** opt-in browser-side semantic reranker to reject subtle meaning drift.
  - **Freeze words** keep exact terms untouched.
  - **Grammar-slip filter** rejects awkward outputs (such as auxiliary/participle mismatches, repeated words, or broken punctuation).
  - **Polish grammar toggle** runs a fast greedy `fluency:` pass on the winning rewrite.
- **Complete Writing Studio:**
  - **12,000+ Offline WordNet Synonyms** (lazy-loaded `synonyms.json`, instant `<1 ms`, zero external APIs) plus stemming fallback.
  - **Before → After Readability Metrics Strip** (Flesch delta, word delta, `%` changed).
  - **Editable Output (`Edit` / `Done`)** and per-sentence **`Restore original`**.
  - **Installable Offline PWA** (`manifest.webmanifest` + service worker caches the app shell for offline use).
  - **Grammar Checker** (`fluency:` mode with per-sentence Accept / Reject / Accept All).
  - **Summarizer** (instant client-side extractive TF-IDF ranking, paragraph or bullets, Short/Medium/Long).
  - **Readability & Naturalness Coach** (Flesch score, passive voice, filler words, AI clichés, sentence rhythm/burstiness, repeated starters, one-click conciseness fixes).
  - **Compare / Clean word diff**, **Sentence Breakdown** with change meter, **History slide-over drawer** (private `localStorage`), Undo/Redo, `.txt`/`.md`/`.rtf` export, Print/PDF stylesheet, and light/dark Indigo + Coral UI.

---

## Models (Hosted Free on Hugging Face)

| Model | Base | Params | Format & Size | Repo |
|---|---|---:|---|---|
| **`paraphraser-v7` Lite** | `google-t5/t5-small` | 60M | `QUInt8` ONNX · **`92.9 MB`** | [`powerkick/openquil-paraphraser-v7-onnx`](https://huggingface.co/powerkick/openquil-paraphraser-v7-onnx) |
| **`paraphraser-v8` Full** | `google/flan-t5-base` | 248M | `QUInt8` ONNX · **`264.2 MB`** | [`powerkick/openquil-paraphraser-v8-onnx`](https://huggingface.co/powerkick/openquil-paraphraser-v8-onnx) |
| **`paraphraser-v8` PyTorch** | `google/flan-t5-base` | 248M | `safetensors` · **`990 MB`** | [`powerkick/openquil-paraphraser-v8`](https://huggingface.co/powerkick/openquil-paraphraser-v8) |

`paraphraser-v8` was trained exclusively on human-written public datasets (`TaPaCo`, `GLUE MRPC/STS-B/QQP`, `PAWS`, `JFLEG`, `ASSET`, and `WikiAuto`) — 31,744 filtered, source-grouped pairs (`eval_loss = 1.2020`).

### Held-out Benchmark (`eval_v7_vs_v8.json`, 22 sentences, 100% entity preservation on all modes)

| Mode | `v7` Sim → `v8` Sim | `v7` Pass → `v8` Pass | `v7` Ratio → `v8` Ratio |
|---|---|---|---|
| `standard` | 0.873 → **0.910** | 77% → **82%** | 1.17 → **0.97** |
| `fluency` | 0.919 → **0.965** | **86%** → 59% | 1.15 → **0.98** |
| `formal` | **0.898** → 0.893 | 77% → **96%** | 1.14 → **1.05** |
| `academic` | 0.878 → **0.908** | 77% → **86%** | 1.23 → 1.31 |
| `simple` | **0.921** → 0.913 | 73% → **86%** | 1.03 → **0.92** |
| `creative` | 0.851 → **0.878** | 86% → 86% | 1.31 → **0.96** |
| `expand` | 0.878 → **0.889** | 82% → **96%** | 1.17 → **1.38** |
| `shorten` | 0.908 → **0.909** | 82% → **86%** | 1.01 → **0.93** |

---

## Architecture

```text
Browser (https://openquil.vercel.app)
 ├── React 19 + Vite (static, $0/mo on Vercel)
 ├── Web Worker (@huggingface/transformers + onnxruntime-web WASM)
 │    ├── Downloads QUInt8 ONNX once from Hugging Face Hub (CORS enabled)
 │    ├── Caches weights permanently in browser storage
 │    └── Entity guard, grammar-slip filter, freeze words & fluency polish
 └── Optional local FastAPI backend (backend/) for GPU dev & NLI/MiniLM reranking
```

- **Production (Vercel, no env vars required):** Automatically runs in **in-browser mode** (`VITE_ENGINE_MODE=browser` forces it during local preview).
- **Local Dev (`npm run dev`):** Connects to the optional local FastAPI backend at `http://127.0.0.1:8000` (auto-detects `models/paraphraser-v8` → `v7` → `v6`).
- **Custom Backend Later:** Set `VITE_API_BASE_URL` on Vercel to point to any self-hosted FastAPI server running `backend/Dockerfile`.

---

## Run Locally

### Frontend (In-Browser or Local Backend)

```bash
cd frontend
npm ci
npm run dev                  # http://localhost:5173 (connects to local backend if running)
# Or test production in-browser mode locally:
# VITE_ENGINE_MODE=browser npm run dev
```

### Optional Local Backend (FastAPI + PyTorch)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt
python -m nltk.downloader wordnet
uvicorn main:app --reload
```

Put your trained weights in `models/paraphraser-v8/` (or set `PARAPHRASER_MODEL_PATH` / `HF_MODEL_REPO`).

### Export Your Own Browser ONNX Bundle (CPU-only)

```bash
python experiments/export_onnx_web.py \
  --model-dir models/paraphraser-v8 \
  --out-dir models/paraphraser-v8-onnx-web
```

`export_onnx_web.py` disables CUDA before importing PyTorch, quantizes encoder/decoder graphs **before** merging KV-cache decoders, and generates `tokenizer.json` for Transformers.js.

---

## Checks & Benchmarks

```bash
# Frontend tests, lint & production build
node --test frontend/src/engine/nlp.test.mjs
npm --prefix frontend run lint
npm --prefix frontend run build

# Backend tests
cd backend && pytest

# Side-by-side ONNX mode benchmark (CPU)
node experiments/test_onnx_modes.mjs
```

---

## Privacy, License & Limitations

- Licensed under [Apache 2.0](LICENSE).
- In browser mode, **your text never leaves your device** — only the one-time public model weights are fetched from Hugging Face.
- First-time visitors wait for the one-time model download (`~93 MB` Lite or `~264 MB` Full), cached permanently afterward.
- History stores up to 20 runs locally in `localStorage`; clear entries on shared devices.
- There is no AI-text detector (OpenQuil focuses on clear, human-controlled rewriting and readability coaching).
