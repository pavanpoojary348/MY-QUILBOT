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

## Completed (UI finish)
- Word diff with Compare/Clean: 20deeab
- Undo/redo and history: 993f249
- Upload/export, freeze chips, sentence alternatives: e9f1fe1
- 360px tabs and touch targets: 4b02728

Verified: pytest (mocked), lint, build, and a one-off Chromium run at 360px with a stubbed API (not committed).
Not verified: real models, iOS Safari, desktop layout.

## Next
1. Run with real models and tune the mode settings.
2. Check on a real iPhone and on desktop.
3. Optional: `/detect-ai` behind `AI_DETECTOR_MODEL` (not built).
4. Inline words in the output are under 38px wide when short.

## Run
`cd backend && pip install -r requirements-dev.txt && pytest`; `cd frontend && npm ci && npm run lint && npm run build`
