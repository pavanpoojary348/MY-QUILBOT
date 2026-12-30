# Handoff

## Status
Branch `feat/quillbot-v2`, from `feat/quillbot-polish` (c987bf0).
- Verified: 24 pytest tests (models mocked), `npm run lint`, `npm run build`.
- Not verified: real model output per mode/level (settings are untuned guesses), UI in a browser, 360px layout.

## Completed
- M1 paraphrase modes, level, freeze words, alternatives + basic UI controls: d6dbc69
- M2 summarizer, grammar changes, capabilities: 1ad9cd2
- M3 (partial) summarizer, stats, grammar accept/reject, status pill, Ctrl/Cmd+Enter: 18fb230
- M4 README: 8bf98ed

## Next
1. Run with real models; check modes, summarizer and grammar in a browser, including at 360px.
2. Word-level diff with toggle (`frontend/src/utils/`).
3. Undo/redo, history drawer, `.txt`/`.md` upload and export.
4. Freeze-word chips, click-sentence alternatives, sidebar/scrollable tabs.
5. Optional `/detect-ai` behind `AI_DETECTOR_MODEL` (not built).

## Run
`cd backend && pip install -r requirements-dev.txt && pytest`; `cd frontend && npm ci && npm run lint && npm run build`
