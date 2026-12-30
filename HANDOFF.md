# Handoff

## Status
Branch `feat/quillbot-v3`, branched from `feat/quillbot-v2` (`b44aec5`).
- Verified locally:
  - `python -m unittest discover -s backend/tests -p test_providers.py -v` -> **8/8 OK** (`0.009s`)
  - `python -m py_compile backend/providers.py backend/main.py backend/tests/test_providers.py` -> **OK**
  - `frontend`: `npm run lint` (`oxlint`) -> **0 warnings, 0 errors**; `npm run build` (`vite`) -> **clean (269ms)**
- Earlier milestones on `feat/quillbot-v2` verified by Claude: 24 mocked `pytest` tests + 360px Chromium flows.
- Not verified yet: live inference against real `models/paraphraser-v6`, live Ollama (`qwen2.5:3b`), live free-tier cloud API key (`LLM_API_KEY`), `pytest` run on `test_api.py` after v3 changes (needs `fastapi`/`httpx`/`pytest` installed), Docker build, iOS Safari & desktop visual pass.

## Completed on `feat/quillbot-v3`
- Pluggable offline & free-tier online provider layer (`backend/providers.py`, stdlib only — `auto`, `t5`, `ollama`, `openai_compat`)
- Real style prompts across all 8 modes (`standard`, `fluency`, `formal`, `academic`, `simple`, `creative`, `expand`, `shorten`)
- Per-occurrence casing fix in `keep_frozen`, `academic` mode, `engine` selector in API & UI, `ProviderError` -> `503` handler
- Abstractive summarization on `ollama` / `openai_compat` (extractive MiniLM MMR fallback on `t5`)
- Writing Coach (long sentences, passive voice, filler words) inside `Stats.jsx`, `.doc` export + `Print / PDF` stylesheet
- `backend/Dockerfile` for free Hugging Face Spaces hosting (port `7860`), updated `backend/.env.example`, `README.md`, and `backend/tests/test_providers.py`

## Next
1. Install `backend/requirements-dev.txt` in a venv and run `pytest` (confirm all 24 `test_api.py` + 8 `test_providers.py` pass).
2. Test live with either Ollama (`ollama pull qwen2.5:3b`), a free-tier Groq/Gemini key in `backend/.env`, or your local `models/paraphraser-v6`.
3. Optionally deploy `backend/` via `Dockerfile` to Hugging Face Spaces (16 GB free CPU) and `frontend/` to Vercel, then add `MY-QUILBOT` to the portfolio!

## Run
`cd backend && python -m unittest discover -s tests -p test_providers.py -v`
`cd backend && pip install -r requirements-dev.txt && pytest`
`cd frontend && npm ci && npm run lint && npm run build`
