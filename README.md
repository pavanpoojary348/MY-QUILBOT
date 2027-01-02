<div align="center">

<img src="frontend/public/og-image.png" alt="OpenQuil — Free, Private Writing Tool" width="760" />

<br />

[![Live Demo](https://img.shields.io/badge/Live-openquil.vercel.app-4338ca?style=flat-square)](https://openquil.vercel.app/)
[![CI](https://img.shields.io/github/actions/workflow/status/pavanpoojary348/OpenQuil/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/pavanpoojary348/OpenQuil/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-312e81?style=flat-square)](LICENSE)
[![Hugging Face v9 ONNX](https://img.shields.io/badge/HF-paraphraser--v9--onnx-f97316?style=flat-square)](https://huggingface.co/powerkick/openquil-paraphraser-v9-onnx)
[![Hugging Face v7 Lite](https://img.shields.io/badge/HF-paraphraser--v7--onnx-6366f1?style=flat-square)](https://huggingface.co/powerkick/openquil-paraphraser-v7-onnx)

</div>

OpenQuil is an open-source writing tool inspired by QuillBot. Instead of paying for a cloud GPU server or wrapping a third-party LLM API, OpenQuil runs **custom fine-tuned T5 models directly inside the visitor's browser** using **Transformers.js + quantized ONNX (`QUInt8`)** — so it stays **100% free, serverless, and private** (your text never leaves your browser).

<div align="center">
  <img src="frontend/public/demo.gif" alt="OpenQuil live walkthrough — Paraphraser, Compare diff, WordNet synonyms, Grammar checker, Readability Coach, and dark mode" width="840" />
</div>

---

## Features

- **8 Paraphrase Modes:** `Standard`, `Fluency`, `Formal`, `Academic`, `Simple`, `Creative`, `Expand`, and `Shorten` — all powered by dedicated fine-tuned mode prefixes.
- **Lite / Full Model Toggle (In-Browser):**
  - **`v7 Lite` (~93 MB):** `google-t5/t5-small` (60M) — fast first visit, loads in ~1.8s once cached.
  - **`v9 Full` (~264 MB):** `google/flan-t5-base` (248M) — continued from `v8` on **43,448 strictly filtered 100% human-written pairs** (`80,545` noisy pairs removed, `3,489` prioritized `JFLEG` grammar corrections, `100%` pass rate on `academic`!).
  - Silently **preloads in the background** as soon as you start typing in Paraphraser or Grammar (and caches permanently in the browser).
- **Quality & Safety Guards:**
  - `introducesNewEntities()`, **`preservesNegation()`**, and **`preservesNumbers()`** protect names, numbers, dates, and polarity.
  - **Clause-aware chunking** splits dense 26+ word sentences on safe boundaries so facts stay intact.
  - **Optional Meaning check (`all-MiniLM-L6-v2` `q8`, `~22 MB`):** opt-in browser-side semantic reranker to reject subtle meaning drift.
  - **Freeze words** keep exact terms untouched.
  - **Grammar-slip filter** rejects awkward outputs (such as auxiliary/participle mismatches, repeated words, or broken punctuation).
  - **Polish grammar toggle** runs a fast greedy `fluency:` pass on the winning rewrite.
- **Complete Writing Toolkit:**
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
| **`paraphraser-v9` Full** | `google/flan-t5-base` | 248M | `QUInt8` ONNX · **`264.2 MB`** | [`powerkick/openquil-paraphraser-v9-onnx`](https://huggingface.co/powerkick/openquil-paraphraser-v9-onnx) |
| **`paraphraser-v9` PyTorch** | `google/flan-t5-base` | 248M | `safetensors` · **`990 MB`** | [`powerkick/openquil-paraphraser-v9`](https://huggingface.co/powerkick/openquil-paraphraser-v9) |
| **`paraphraser-v8` Full** | `google/flan-t5-base` | 248M | `QUInt8` ONNX · **`264.2 MB`** | [`powerkick/openquil-paraphraser-v8-onnx`](https://huggingface.co/powerkick/openquil-paraphraser-v8-onnx) |
| **`paraphraser-v8` PyTorch** | `google/flan-t5-base` | 248M | `safetensors` · **`990 MB`** | [`powerkick/openquil-paraphraser-v8`](https://huggingface.co/powerkick/openquil-paraphraser-v8) |

`paraphraser-v9` continued fine-tuning from `v8` on 43,448 strictly filtered human-written pairs (`TaPaCo`, `GLUE MRPC/STS-B/QQP`, `PAWS`, `JFLEG` prioritized, `ASSET`, and `WikiAuto`) with training-time negation, discourse, number, proper-noun, entity, and grammar-slip filters (`80,545` noisy pairs removed).

### Held-out Benchmark (`eval_v8_vs_v9.json`, 22 sentences, 100% entity preservation on all modes)

| Mode | `v8` Pass → `v9` Pass | `v8` Div → `v9` Div | `v8` Uniq → `v9` Uniq | `v8` Lat → `v9` Lat |
|---|---|---|---|---|
| `academic` | 86% → **100%** | 0.535 → **0.602** | 4.8 → **5.4/8** | 346ms → 371ms |
| `formal` | 77% → **86%** | 0.482 → **0.523** | 3.9 → **4.9/8** | 325ms → 329ms |
| `simple` | 82% → **91%** | 0.416 → **0.521** | 3.3 → **4.4/8** | 288ms → 288ms |
| `standard` | 86% → 86% | 0.495 → **0.530** | 5.0 → **5.4/8** | 443ms → **333ms** |
| `creative` | 96% → 96% | 0.591 → **0.632** | 7.3 → 7.3/8 | 344ms → 378ms |
| `expand` | **96%** → 86% | **0.555** → 0.513 | 5.5 → **5.8/8** | 415ms → 439ms |
| `shorten` | **91%** → 82% | **0.487** → 0.472 | **4.5** → 4.3/8 | 292ms → **277ms** |
| `fluency` | **68%** → 64% | **0.380** → 0.346 | 2.6 → 2.6/8 | 300ms → **287ms** |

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
