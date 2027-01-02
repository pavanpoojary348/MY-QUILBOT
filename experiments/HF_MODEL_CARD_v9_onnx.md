---
license: apache-2.0
language:
  - en
base_model: google/flan-t5-base
tags:
  - onnx
  - transformers.js
  - paraphrase
  - t5
  - openquil
---

# OpenQuil `paraphraser-v9` (Quantized ONNX for Browser Inference)

Quantized `QUInt8` ONNX export of OpenQuil's **`paraphraser-v9`** (`google/flan-t5-base`, 248M params) — continued from `v8` on **43,448 strictly filtered 100% human-written pairs** (80,545 noisy/weak pairs removed) with **training-time guards** for negation polarity, contrast↔cause discourse, numbers/years, proper-noun retention, entity invention, and grammar slips.

## Benchmark vs `v8` (`eval_v8_vs_v9.json`, 22 held-out sentences, 100% entity preserved)

| Mode | `v8` Pass → `v9` Pass | `v8` Div → `v9` Div | `v8` Uniq → `v9` Uniq |
|---|---|---|---|
| `academic` | 86% → **100%** | 0.535 → **0.602** | 4.8 → **5.4/8** |
| `formal` | 77% → **86%** | 0.482 → **0.523** | 3.9 → **4.9/8** |
| `simple` | 82% → **91%** | 0.416 → **0.521** | 3.3 → **4.4/8** |
| `standard` | 86% → 86% | 0.495 → **0.530** | 5.0 → **5.4/8** |
| `creative` | 96% → 96% | 0.591 → **0.632** | 7.3 → 7.3/8 |
| `expand` | **96%** → 86% | **0.555** → 0.513 | 5.5 → **5.8/8** |
| `shorten` | **91%** → 82% | **0.487** → 0.472 | **4.5** → 4.3/8 |
| `fluency` | **68%** → 64% | **0.380** → 0.346 | 2.6 → 2.6/8 |

## Highlights
- **`3,489` prioritized `JFLEG` grammar pairs** (`"Yesterday I buyed a new laptop and it work very good."` → `"Yesterday I bought a new laptop and it worked very well."`).
- **2× faster ONNX load** (`2.9s` vs `5.8s` on CPU in Transformers.js).
- **Zero third-party LLM synthetic pairs** — 100% open human-written corpora (`TaPaCo`, `MRPC`, `STS-B`, `PAWS`, `JFLEG`, `ASSET`, `WikiAuto`, capped `QQP`).
