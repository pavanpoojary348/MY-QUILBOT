"""Quantitative multi-mode benchmark comparing one or more local T5 models.

Uses batched generation (num_return_sequences) and automatically detects
my_quilbot_meta.json so legacy single-prefix models (v6) and multi-mode models
(v7) can be compared fairly side-by-side.

Usage:
  python experiments/run_eval_v7.py --models models/paraphraser-v6 models/paraphraser-v7
  python experiments/run_eval_v7.py --models models/paraphraser-v7 --modes standard formal simple shorten expand --json-out eval_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from eval_set import EVAL_SENTENCES  # noqa: E402
from v7_utils import (  # noqa: E402
    MODE_PREFIXES,
    format_prefixed_input,
    length_ratio,
    load_model_meta,
    normalize_text,
    word_overlap,
)


def _introduces_new_entities(original: str, candidate: str) -> bool:
    import main as backend_main

    return backend_main.introduces_new_entities(original, candidate)


def evaluate_model(model_path: str, modes: list[str], num_candidates: int, embedder) -> dict:
    import torch
    from sentence_transformers import util
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    meta = load_model_meta(model_path)
    use_prefixes = bool(meta and meta.get("mode_prefixes"))
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    mode_results = {}
    print(f"\n=== Evaluating {model_path} (mode_prefixes={use_prefixes}, device={device}) ===")

    for mode in modes:
        sims, divs, ratios, entity_ok, passed, distinct_counts, latencies_ms = [], [], [], [], [], [], []
        samples = []

        for sentence in EVAL_SENTENCES:
            prompt = format_prefixed_input(mode, sentence) if use_prefixes else "paraphrase: " + sentence
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_length=128,
                    do_sample=True,
                    top_p=0.9,
                    temperature=1.2 if mode == "creative" else 0.95,
                    num_return_sequences=num_candidates,
                )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)

            emb = embedder.encode([sentence, *texts], convert_to_tensor=True)
            cand_sims = util.cos_sim(emb[0], emb[1:])[0].tolist()

            orig_norm = normalize_text(sentence)
            unique_texts = {normalize_text(t) for t in texts if normalize_text(t) and normalize_text(t) != orig_norm}
            distinct_counts.append(len(unique_texts))

            scored = []
            for text, sim in zip(texts, cand_sims):
                ov = word_overlap(sentence, text)
                ratio = length_ratio(sentence, text)
                no_new_ent = not _introduces_new_entities(sentence, text)
                scored.append((text, ov, sim, ratio, no_new_ent))

            valid = [c for c in scored if c[2] >= 0.80 and 0.08 <= c[1] <= 0.70 and c[4]]
            best = min(valid, key=lambda c: c[1]) if valid else max(scored, key=lambda c: c[2])

            passed.append(1 if valid else 0)
            sims.append(best[2])
            divs.append(1.0 - best[1])
            ratios.append(best[3])
            entity_ok.append(1 if best[4] else 0)

            if len(samples) < 3:
                samples.append({"original": sentence, "output": best[0], "sim": round(best[2], 3), "ratio": round(best[3], 2)})

        n = len(EVAL_SENTENCES)
        summary = {
            "mean_similarity": round(sum(sims) / n, 3),
            "mean_lexical_diversity": round(sum(divs) / n, 3),
            "mean_length_ratio": round(sum(ratios) / n, 3),
            "entity_preserved_rate": round(sum(entity_ok) / n, 3),
            "pass_rate": round(sum(passed) / n, 3),
            "mean_distinct_candidates": round(sum(distinct_counts) / n, 2),
            "mean_latency_ms": round(sum(latencies_ms) / n, 1),
            "samples": samples,
        }
        mode_results[mode] = summary
        print(
            f"  [{mode:8s}] sim={summary['mean_similarity']:.3f}  div={summary['mean_lexical_diversity']:.3f}  "
            f"ratio={summary['mean_length_ratio']:.2f}  ent={summary['entity_preserved_rate']:.0%}  "
            f"pass={summary['pass_rate']:.0%}  uniq={summary['mean_distinct_candidates']:.1f}/{num_candidates}  "
            f"lat={summary['mean_latency_ms']:.0f}ms"
        )

    return {"model": model_path, "mode_prefixes": use_prefixes, "modes": mode_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MY-QUILBOT T5 models across modes.")
    parser.add_argument("--models", nargs="+", required=True, help="One or more model directories.")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(MODE_PREFIXES.keys()),
        choices=list(MODE_PREFIXES.keys()),
    )
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    reports = [evaluate_model(m, args.modes, args.num_candidates, embedder) for m in args.models]

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nSaved JSON benchmark report to {out_path}")


if __name__ == "__main__":
    main()
