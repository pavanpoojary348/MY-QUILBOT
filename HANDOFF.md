# Handoff

## Status
Branch `feat/quillbot-polish`. All four milestones are written.
- Verified: 15 pytest tests (models mocked), `npm run lint`, `npm run build`.
- Not verified: real model inference, `pip install -r requirements.txt`, the UI in a browser, phone layout.
- Not pushed by the agent: it had no GitHub credentials.

## Completed
- M1 backend fixes: 
- M2 tests: 
- M3 React UI: b74863e
- M4 README: 526790d

## Next
1. Push the branch.
2. Run with real models; try each feature, including a missing-weights start.
3. Check the UI on desktop and at 360px width.

## Notes and known limits
- Models load on first request, so the first call is slow.
- A sentence over 128 tokens is kept as-is by the paraphraser.
- Editing the output with synonyms does not update the sentence-by-sentence list.
- `frontend/src/App.css` and `src/assets/` are unused leftovers.
- Run and test commands are in README.md.
