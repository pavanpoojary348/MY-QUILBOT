---
license: apache-2.0
language:
  - en
base_model: google/flan-t5-base
tags:
  - paraphrasing
  - text-simplification
  - t5
  - flan-t5
  - writing-assistant
---

# MY-QUILBOT `paraphraser-v8`

A custom multi-mode encoder-decoder Transformer fine-tuned from `google/flan-t5-base` (248M) on **100% human-written public datasets** — zero LLM/ChatGPT synthetic pairs at training or runtime.

## Supported Mode Control Prefixes
| Mode | Input Prefix |
|---|---|
| Standard | `paraphrase: <sentence>` |
| Fluency | `fluency: <sentence>` |
| Formal | `formal: <sentence>` |
| Academic | `academic: <sentence>` |
| Simple | `simple: <sentence>` |
| Creative | `creative: <sentence>` |
| Expand | `expand: <sentence>` |
| Shorten | `shorten: <sentence>` |

## Training Data (31,744 pairs, leak-free source-grouped split)
- `community-datasets/tapaco` (en) — everyday & greeting paraphrases
- `nyu-mll/glue` (`mrpc`, `stsb`) — news & semantic similarity pairs
- `google-research-datasets/paws` (`labeled_final`) — adversarial human paraphrases
- `jfleg` — human fluency corrections
- `facebook/asset` & `GEM/wiki_auto_asset_turk` — Wikipedia ↔ Simple English pairs

Detokenized, `<SEP>`-cleaned, and entity-fidelity filtered on `expand`/`formal`/`academic`/`creative`.
Validation loss: **`1.2020`** (`eval_loss`, 2 epochs, Adafactor, `bf16`).

## Evaluation (`eval_v7_vs_v8.json`, 22-sentence held-out set)
| Mode | Similarity | Length Ratio | Pass Rate | Entity Preserved |
|---|---|---|---|---|
| `standard` | 0.910 | 0.97× | 82% | 100% |
| `fluency` | 0.965 | 0.98× | 59% | 100% |
| `formal` | 0.893 | 1.05× | 96% | 100% |
| `academic` | 0.908 | 1.31× | 86% | 100% |
| `simple` | 0.913 | 0.92× | 86% | 100% |
| `creative` | 0.878 | 0.96× | 86% | 100% |
| `expand` | 0.889 | 1.38× | 96% | 100% |
| `shorten` | 0.909 | 0.93× | 86% | 100% |

## Limitations
- Best on factual, news, academic, and general sentences; very short/slangy inputs can fall back to the original under safety gates.
- Intended to be served alongside MiniLM similarity, entity checks, and optional grammar polish (see the [MY-QUILBOT repo](https://github.com/pavanpoojary348/MY-QUILBOT)).
