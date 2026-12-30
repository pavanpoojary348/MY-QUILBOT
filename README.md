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
pip install -r requirements.txt
python -m nltk.downloader wordnet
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

`/paraphrase` and `/paraphrase-paragraph` also accept `mode` (`standard`, `fluency`, `formal`, `simple`, `creative`, `expand`, `shorten`), `synonyms_level` (1–3) and `freeze_words` (up to 20 terms). Each sentence returns up to 3 `alternatives`.

Modes only tune sampling and candidate filtering of the single `paraphraser-v6` model; none is separately trained, so differences can be subtle, and `expand`/`shorten`/`formal` often keep the original or cannot guarantee the style. Freeze words work by rejecting rewrites that drop a term.

## Other tools

| Endpoint | Body | Returns |
|---|---|---|
| `POST /summarize` | `{text, length: short\|medium\|long, format: paragraph\|bullets}` (max 20000) | `{summary, original_words, summary_words}` |
| `GET /capabilities` | | enabled features (also in `/health`) |

`/grammar` also returns `changes`, one `{original, corrected, changed, confident, line}` per sentence or long-sentence chunk.

The summarizer is extractive: it picks 20%, 40% or 60% of your sentences and writes no new text. Readability & Stats runs in the browser; its syllable count is an English estimate. There is no AI detector.

The editor has a word diff (Compare / Clean), Undo/Redo, `.txt`/`.md` upload and export, freeze-word chips and per-sentence alternatives. History keeps the last 20 runs, including your text, in this browser’s `localStorage`; delete entries on shared computers. A restored run shows the result as first returned, without later edits.
