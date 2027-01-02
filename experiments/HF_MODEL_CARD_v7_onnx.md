---
license: apache-2.0
language:
  - en
base_model: google-t5/t5-small
tags:
  - onnx
  - transformers.js
  - paraphrase
  - t5
  - openquil
---

# OpenQuil `paraphraser-v7` Lite (Quantized ONNX for Fast Browser Inference)

Lightweight `QUInt8` ONNX export of OpenQuil's **`paraphraser-v7`** (`google-t5/t5-small`, 60M params) for fast first-time browser downloads on [OpenQuil](https://openquil.vercel.app/).

## Key Properties

- **Fast first visit (~93 MB vs ~264 MB for `v8`)** — loads in under a second once cached.
- **Merged KV-cache decoder** (`onnx/encoder_model_quantized.onnx` + `onnx/decoder_model_merged_quantized.onnx`), dynamically quantized to `QUInt8` before merging.
- **8 writing modes** via prompt prefixes:
  - `paraphrase: ` (standard)
  - `fluency: ` (also powers grammar correction)
  - `formal: `
  - `academic: `
  - `simple: `
  - `creative: `
  - `expand: `
  - `shorten: `

For higher-quality 248M `google/flan-t5-base` inference, see [`powerkick/openquil-paraphraser-v8-onnx`](https://huggingface.co/powerkick/openquil-paraphraser-v8-onnx).
