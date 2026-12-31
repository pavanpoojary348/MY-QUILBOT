# MY-QUILBOT v7 — Custom Multi-Mode T5 Pipeline

Train your own QuillBot-style **multi-mode encoder-decoder T5** (`paraphrase:`, `fluency:`, `formal:`, `academic:`, `simple:`, `creative:`, `expand:`, `shorten:`) with zero external LLM APIs at runtime.

## Quick Start (Google Colab Free T4 GPU or Local GPU)

```bash
pip install -r backend/requirements-ml.txt datasets accelerate
```

### 1. Build the leak-free multi-mode dataset
Uses open Hugging Face datasets (`qqp`, `paws`, `facebook/asset`, optional `wiki_auto` / `gyafc`, and multi-reference `humarin/chatgpt-paraphrases`) grouped by normalized source sentence so train/val/test never leak across modes:

```bash
python experiments/prepare_dataset_v7.py --per-mode 8000
```

Outputs `training_data_v7_split/` and `training_data_v7_split/dataset_stats.json`.

### 2. Fine-tune `paraphraser-v7`
```bash
python experiments/train_model_v7.py \
  --base-model google-t5/t5-small \
  --epochs 3 \
  --batch-size 16 \
  --grad-accum 2
```

For stronger mode separation (if you have a T4/L4 GPU):
```bash
python experiments/train_model_v7.py \
  --base-model google/flan-t5-base \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 2e-4
```

This writes `my_quilbot_meta.json` inside `models/paraphraser-v7/` so `backend/main.py` automatically enables true mode control prefixes while staying 100% compatible with legacy `models/paraphraser-v6/`.

### 3. Benchmark `v6` vs `v7` quantitatively
```bash
python experiments/run_eval_v7.py \
  --models models/paraphraser-v6 models/paraphraser-v7 \
  --json-out eval_v7.json
```

Reports per-mode **MiniLM similarity**, **lexical diversity**, **length ratio** (verifying `shorten` < 1.0 and `expand` > 1.0), **entity preservation rate**, **pass rate**, **distinct candidates**, and **latency (ms)**.

### 4. Serve locally (zero external API calls)
```powershell
$env:PARAPHRASER_MODEL_PATH = "../models/paraphraser-v7"
$env:REWRITE_ENGINE = "t5"
cd backend; .\.venv\Scripts\uvicorn.exe main:app --reload
```

Verify `/health` shows `"paraphraser_mode_prefixes": true`.

### 5. Optional: INT8 ONNX export for faster CPU hosting
```bash
pip install "optimum[onnxruntime]"
python experiments/export_onnx.py --model-dir models/paraphraser-v7 --quantize
```
