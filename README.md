# MY-QUILBOT

AI-powered writing assistant focused on paraphrasing, grammar improvement, and AI-assisted writing.

## 🚀 Project Overview

MY-QUILBOT is an AI Writing Assistant project inspired by tools such as QuillBot.

The goal of this project is to build our own writing-assistance system rather than simply depending on an external paraphrasing API.

The system is being developed using machine learning and NLP techniques, with custom fine-tuned models and an evaluation pipeline for measuring paraphrasing quality.

## 🎯 Main Goals

- Generate meaningful paraphrases while preserving the original meaning
- Improve sentence fluency and readability
- Detect AI-generated text (planned, not built)
- Detect and correct grammar errors
- Build independent NLP models for different writing-assistance tasks
- Provide a backend API for integrating the models into an application
- Continuously evaluate and improve model quality

## 🧠 Current Architecture

A React + Vite frontend (`frontend/`) calls a FastAPI backend (`backend/`). Models load on first use:

| Feature | Model |
|---|---|
| Paraphrasing | local fine-tuned T5, `paraphraser-v6` |
| Meaning check | `all-MiniLM-L6-v2` |
| Grammar | `vennify/t5-base-grammar-correction` |
| Synonyms | WordNet candidates ranked by `bert-base-uncased` |

**The paraphraser weights are not in git.** Put them in `models/paraphraser-v6/` or set `PARAPHRASER_MODEL_PATH`. Without them, paraphrasing returns 503 and the other features still work. The other models download on first use.

## Run the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # lite: Ollama or Groq/Gemini API (fast, no PyTorch)
# Or for full local T5 + MiniLM + BERT stack:
# pip install -r requirements-ml.txt
# python -m nltk.downloader wordnet
uvicorn main:app --reload      # add --env-file .env to use a .env file
```

## Run the frontend

```bash
cd frontend
npm ci
npm run dev                    # http://localhost:5173
```

Set `VITE_API_BASE_URL` in `frontend/.env` if the backend is not at `http://127.0.0.1:8000`. Set `CORS_ORIGINS` for the backend if the frontend runs on another origin.

## API

| Endpoint | Body | Returns |
|---|---|---|
| `GET /` | | status message |
| `GET /health` | | which models are loaded, load errors, weights found |
| `POST /paraphrase` | `{text}` (max 1000) | `{original, paraphrased, confident}` |
| `POST /paraphrase-paragraph` | `{text}` (max 5000) | `{original, paraphrased, sentences}` |
| `POST /grammar` | `{text}` (max 5000) | `{original, corrected, confident}` |
| `POST /synonyms` | `{text, word}` | `{word, synonyms}` |

Blank or oversized input returns 422; an unavailable model returns 503.

## Checks

```bash
cd backend && pip install -r requirements-dev.txt && pytest
cd frontend && npm run lint && npm run build
```

## Paraphrase options

`/paraphrase` and `/paraphrase-paragraph` accept `mode` (`standard`, `fluency`, `formal`, `academic`, `simple`, `creative`, `expand`, `shorten`), `synonyms_level` (1–3), `freeze_words` (up to 20 terms), and optional `engine` (`auto`, `t5`, `ollama`, `openai_compat`). Each sentence returns up to 3 `alternatives`.

## Pluggable Free Engines (Offline & Online)

Choose your engine in the header dropdown or via `REWRITE_ENGINE` (see `backend/.env.example`):

| Engine | Runs Where | Best For | Env Vars |
|---|---|---|---|
| **`t5`** | Local offline | Your custom fine-tuned `paraphraser-v6` + `vennify` grammar + MiniLM extractive summary | `PARAPHRASER_MODEL_PATH` |
| **`ollama`** | Local offline (free) | True style-aware `Formal`, `Academic`, `Simple`, `Expand`, `Shorten` + abstractive summary | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (e.g. `qwen2.5:3b`) |
| **`openai_compat`** | Online free tier | Fast public hosting using Groq / Gemini / OpenRouter OpenAI-compatible API | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` |
| **`auto`** *(default)* | Smart fallback | Prefers Cloud API (if key set) → Ollama (if running) → Local T5 | — |

On `t5`, modes only tune sampling and candidate filtering of the single `paraphraser-v6` model, so differences can be subtle; on `ollama` or `openai_compat`, each mode uses a dedicated style instruction prompt. Freeze words protect exact terms across every engine (restoring original casing per occurrence).

## Free Public Deployment

- **Option A — All-in-one on Vercel Services (Beta) + Free Groq/Gemini API (Fastest, `<1s` responses):**
  1. Import `MY-QUILBOT` into **Vercel** (`vercel.json` configures two services: `frontend` Vite + `backend` FastAPI using lightweight `backend/requirements.txt` — no PyTorch!).
  2. Add Environment Variable **`LLM_API_KEY`** (free key from Groq or Gemini OpenAI-compat; optional `LLM_MODEL` e.g. `openai/gpt-oss-120b` for Groq, or `LLM_BASE_URL` + `LLM_MODEL` for Gemini).
  3. Deploy! Frontend defaults to `/api` in production builds — zero CORS setup needed.
- **Option B — Full PyTorch Stack on Hugging Face Spaces + Vercel:**
  - Deploy `backend/Dockerfile` to **Hugging Face Spaces** (Docker SDK, free 16 GB RAM CPU tier, port `7860`). Set `CORS_ORIGINS` to your Vercel URL, and deploy `frontend/` to Vercel with `VITE_API_BASE_URL` pointing to your Space URL.
- **Lite local backend (no PyTorch):** `pip install -r backend/requirements-lite.txt` (works with Ollama or Groq/Gemini).

## Other tools

| Endpoint | Body | Returns |
|---|---|---|
| `POST /summarize` | `{text, length: short\|medium\|long, format: paragraph\|bullets, engine?}` (max 20000) | `{summary, original_words, summary_words, mode}` |
| `GET /capabilities` | | enabled features & provider readiness (also in `/health`) |

`/grammar` also returns `changes`, one `{original, corrected, changed, confident, line}` per sentence or long-sentence chunk.

With `t5`, the summarizer is extractive (MiniLM centroid + MMR picks 20% / 40% / 60% of sentences); with `ollama` or `openai_compat`, it generates an abstractive summary. **Readability & Writing Coach** runs 100% client-side (Flesch score, long sentences `>25` words, passive voice hits, weak/filler words, repeated terms). There is no AI detector.

The editor has a word diff (Compare / Clean), Undo/Redo, `.txt`/`.md`/`.rtf` export, `Print / PDF` stylesheet, `.txt`/`.md` upload, freeze-word chips, and per-sentence alternatives. History keeps the last 20 runs, including your text, in this browser’s `localStorage`; delete entries on shared computers. A restored run shows the result as first returned, without later edits.
