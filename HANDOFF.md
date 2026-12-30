# Handoff

## Status
Branch `feat/quillbot-v2`, from `feat/quillbot-polish` (c987bf0).
- Verified: 19 pytest tests (models mocked), `npm run lint`, `npm run build`.
- Not verified: real model output per mode/level (settings are untuned guesses), UI in a browser, 360px layout.

## Completed
- M1 paraphrase modes, level, freeze words, alternatives + basic UI controls: d6dbc69

## Next
1. M2: `POST /summarize` (embedder, centroid + MMR, length/format); `changes[]` on `/grammar`; capabilities in `/health`; tests.
2. M3 grammar accept/reject, word diff (`frontend/src/utils/`), Summarizer, Readability & Stats.
3. M3 health pill, freeze-word chips, click-sentence alternatives, undo/redo, Ctrl/Cmd+Enter, history, upload/export, 360px pass.
4. M4 README and final verification.

## Run
`cd backend && pip install -r requirements-dev.txt && pytest`; `cd frontend && npm ci && npm run lint && npm run build`
