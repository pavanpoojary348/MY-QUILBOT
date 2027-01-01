---
title: MY-QUILBOT Backend
emoji: ✍️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# MY-QUILBOT Backend (Hugging Face Spaces — Free CPU Tier)

FastAPI backend serving the custom **MY-QUILBOT `paraphraser-v8`** (`google/flan-t5-base`, trained strictly on public human-written datasets) plus MiniLM semantic checks, NLI contradiction filtering, `vennify/t5-base-grammar-correction`, and WordNet + BERT contextual synonyms.

## Space Environment Variables (Settings → Variables and secrets)
| Variable | Value |
|---|---|
| `HF_MODEL_REPO` | `pavanpoojary348/my-quilbot-paraphraser-v8` *(your public HF model repo)* |
| `REWRITE_ENGINE` | `t5` *(100% your own model, zero external AI APIs)* |
| `CORS_ORIGINS` | Your Vercel frontend URL, e.g. `https://my-quilbot.vercel.app` |
| `DEVICE` | `cpu` *(optional; auto-falls back to CPU on Spaces)* |

## Files to Upload to Your Space
Upload `Dockerfile`, `requirements-ml.txt`, `main.py`, `providers.py`, and this `README.md`.
