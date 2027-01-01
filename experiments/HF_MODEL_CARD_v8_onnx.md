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
  - text2text-generation
  - openquil
pipeline_tag: text2text-generation
---

# OpenQuil `paraphraser-v8` (Quantized ONNX for Browser Inference)

Quantized `QUInt8` ONNX export of [`powerkick/openquil-paraphraser-v8`](https://huggingface.co/powerkick/openquil-paraphraser-v8) built specifically for **100% private, serverless in-browser inference** with **Transformers.js** (`@huggingface/transformers`) on [OpenQuil](https://openquil.vercel.app/).

## Key Properties

- **100% human-written training data** — fine-tuned from `google/flan-t5-base` on public human datasets (TaPaCo, GLUE MRPC/STS-B/QQP, PAWS, JFLEG, ASSET, WikiAuto). No third-party LLM synthetic pairs.
- **Merged KV-cache decoder** (`onnx/encoder_model_quantized.onnx` + `onnx/decoder_model_merged_quantized.onnx`), dynamically quantized to `QUInt8` **before** merging for full INT8 coverage.
- **8 writing modes** via prompt prefixes:
  - `paraphrase: ` (standard)
  - `fluency: ` (also powers grammar correction)
  - `formal: `
  - `academic: `
  - `simple: `
  - `creative: `
  - `expand: `
  - `shorten: `

## Usage with Transformers.js

```javascript
import { pipeline } from "@huggingface/transformers";

const generator = await pipeline(
  "text2text-generation",
  "powerkick/openquil-paraphraser-v8-onnx",
  { dtype: "q8", device: "wasm" }
);

const output = await generator("formal: The team finished the project ahead of schedule.", {
  max_new_tokens: 128,
  repetition_penalty: 1.15,
  no_repeat_ngram_size: 3,
});
console.log(output[0].generated_text);
```
