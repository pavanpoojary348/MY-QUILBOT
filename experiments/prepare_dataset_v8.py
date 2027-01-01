"""Build the MY-QUILBOT v8 100% HUMAN-WRITTEN multi-mode dataset.

Zero LLM/ChatGPT/synthetic pairs anywhere — built strictly from open,
human-authored corpora:
  - community-datasets/tapaco (en): everyday, casual & greeting paraphrases
  - nyu-mll/glue (mrpc, stsb):      human news & similarity paraphrases
  - google-research-datasets/paws:  human-verified adversarial paraphrases
  - nyu-mll/glue (qqp):             small capped slice (so questions don't hijack greetings)
  - facebook/asset:                 human crowdsourced simplifications
  - GEM/wiki_auto_asset_turk:       483k Wikipedia <-> Simple English pairs
  - jfleg:                          human fluency & grammar corrections

Applies detokenization (fixes spaces before punctuation in MRPC/WikiAuto/JFLEG),
deduplication, strict cleaning, and source-grouped train/val/test splits
(zero leakage across modes).

Usage:
  python experiments/prepare_dataset_v8.py --per-mode 6000
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from v7_utils import (  # noqa: E402
    MODE_PREFIXES,
    grouped_split,
    is_academic_pair,
    is_clean_pair,
    is_formal_pair,
    length_ratio,
    normalize_text,
    word_overlap,
)


def _no_new_entities(source: str, target: str) -> bool:
    import main as backend_main

    return not backend_main.introduces_new_entities(source, target)


def detokenize(text: str) -> str:
    """Fix PTB-style spaces around punctuation/contractions/quotes found in MRPC/WikiAuto/JFLEG."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"\s*<SEP>\s*", " ", s)
    s = re.sub(r"\s+([.,!?;:%)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"\s+n['’]t\b", "n't", s, flags=re.I)
    s = re.sub(r"\s+['’](s|re|ve|ll|d|m)\b", r"'\1", s, flags=re.I)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace("`` ", '"').replace(" ''", '"')
    # Collapse doubled spaces and restore clean sentence spacing.
    return s.strip()


def _add_pair(buckets, seen, mode: str, source: str, target: str, cap: int, min_words: int = 2) -> bool:
    if len(buckets[mode]) >= cap:
        return False
    s = detokenize(source)
    t = detokenize(target)
    if not is_clean_pair(s, t, min_words=min_words, max_words=65):
        return False
    key = (mode, normalize_text(s), normalize_text(t))
    if key in seen:
        return False
    seen.add(key)
    buckets[mode].append({"mode": mode, "source": s, "target": t})
    return True


def _add_tapaco(buckets, seen, cap: int, seed: int) -> None:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("community-datasets/tapaco", "en")["train"]
    clusters: dict[str, list[str]] = defaultdict(list)
    for row in ds:
        p = (row.get("paraphrase") or "").strip()
        if p:
            clusters[row["paraphrase_set_id"]].append(p)

    cluster_ids = list(clusters.keys())
    rng.shuffle(cluster_ids)

    std_cap = int(cap * 0.45)
    cre_cap = int(cap * 0.50)
    greeting_re = re.compile(
        r"\b(?:hello|hi|hey|good morning|good evening|good afternoon|how are you|"
        r"thanks|thank you|sorry|please|bye|goodbye|welcome|nice to meet)\b",
        re.I,
    )

    for cid in cluster_ids:
        sents = clusters[cid]
        if len(sents) < 2:
            continue
        # Prioritize everyday greetings/conversational clusters so casual chat is well-represented.
        has_greeting = any(greeting_re.search(x) for x in sents)
        pairs = list(itertools.combinations(sents[:6], 2))
        rng.shuffle(pairs)
        for a, b in pairs:
            ov = word_overlap(a, b)
            min_w = 2 if has_greeting else 3
            if 0.12 <= ov <= 0.55 and len(buckets["standard"]) < std_cap:
                _add_pair(buckets, seen, "standard", a, b, std_cap, min_words=min_w)
            if 0.08 <= ov <= 0.35 and len(buckets["creative"]) < cre_cap:
                _add_pair(buckets, seen, "creative", a, b, cre_cap, min_words=min_w)
            if 0.50 <= ov <= 0.85 and is_formal_pair(a, b):
                _add_pair(buckets, seen, "formal", a, b, cap // 4, min_words=3)
            # Also add unpunctuated lowercase greeting augmentation (matches real chat typing!).
            if has_greeting and len(buckets["standard"]) < std_cap and 0.15 <= ov <= 0.65:
                casual_a = re.sub(r"[.!?,;:]", "", a).lower().strip()
                if casual_a and casual_a != normalize_text(b):
                    _add_pair(buckets, seen, "standard", casual_a, b, std_cap, min_words=2)
                    _add_pair(buckets, seen, "fluency", casual_a, b, cap // 3, min_words=2)
        if len(buckets["standard"]) >= std_cap and len(buckets["creative"]) >= cre_cap:
            break
    print(
        f"[tapaco] standard={len(buckets['standard'])}, creative={len(buckets['creative'])}, "
        f"fluency={len(buckets['fluency'])}, formal={len(buckets['formal'])}"
    )


def _add_mrpc_stsb_paws_qqp(buckets, seen, cap: int, seed: int) -> None:
    from datasets import load_dataset

    rng = random.Random(seed)

    # MRPC (human news paraphrases)
    mrpc = load_dataset("nyu-mll/glue", "mrpc")["train"]
    for ex in mrpc:
        if ex.get("label") != 1:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.20 <= ov <= 0.62:
            _add_pair(buckets, seen, "standard", s, t, cap)
        if 0.55 <= ov <= 0.85:
            _add_pair(buckets, seen, "fluency", s, t, cap)
        if 0.12 <= ov <= 0.42:
            _add_pair(buckets, seen, "creative", s, t, cap)
        if is_formal_pair(s, t):
            _add_pair(buckets, seen, "formal", s, t, cap)
        if is_academic_pair(s, t):
            _add_pair(buckets, seen, "academic", s, t, cap)
    print(
        f"[mrpc] standard={len(buckets['standard'])}, fluency={len(buckets['fluency'])}, "
        f"creative={len(buckets['creative'])}, academic={len(buckets['academic'])}"
    )

    # STS-B (human semantic similarity >= 4.2/5.0)
    stsb = load_dataset("nyu-mll/glue", "stsb")["train"]
    for ex in stsb:
        if float(ex.get("label", 0.0)) < 4.2:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.18 <= ov <= 0.60:
            _add_pair(buckets, seen, "standard", s, t, cap)
        if 0.08 <= ov <= 0.36:
            _add_pair(buckets, seen, "creative", s, t, cap)
        if 0.55 <= ov <= 0.84:
            _add_pair(buckets, seen, "fluency", s, t, cap)

    # PAWS (human-verified adversarial paraphrases)
    paws = load_dataset("google-research-datasets/paws", "labeled_final")["train"]
    paws_std_cap = int(cap * 0.85)
    for ex in paws:
        if ex.get("label") != 1:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.22 <= ov <= 0.62:
            _add_pair(buckets, seen, "standard", s, t, paws_std_cap)
        if 0.52 <= ov <= 0.86:
            _add_pair(buckets, seen, "fluency", s, t, cap)
        if 0.15 <= ov <= 0.40:
            _add_pair(buckets, seen, "creative", s, t, cap)
    print(
        f"[stsb+paws] standard={len(buckets['standard'])}, fluency={len(buckets['fluency'])}, "
        f"creative={len(buckets['creative'])}"
    )

    # JFLEG (real human fluency/grammar corrections)
    jfleg = load_dataset("jfleg")
    for split_name in ("validation", "test"):
        for ex in jfleg[split_name]:
            src = ex.get("sentence", "")
            for corr in (ex.get("corrections") or [])[:2]:
                _add_pair(buckets, seen, "fluency", src, corr, cap)
    print(f"[jfleg] fluency={len(buckets['fluency'])}")

    # Small QQP slice (<= 15% of standard) so question-bias never overwhelms statements/greetings!
    qqp_cap = len(buckets["standard"]) + int(cap * 0.15)
    if qqp_cap <= cap:
        qqp = load_dataset("nyu-mll/glue", "qqp")["train"]
        indices = list(range(min(len(qqp), 80000)))
        rng.shuffle(indices)
        for idx in indices:
            ex = qqp[idx]
            if ex.get("label") != 1:
                continue
            ov = word_overlap(ex["question1"], ex["question2"])
            if 0.18 <= ov <= 0.52:
                _add_pair(buckets, seen, "standard", ex["question1"], ex["question2"], min(cap, qqp_cap))
            if len(buckets["standard"]) >= min(cap, qqp_cap):
                break
    print(f"[qqp-capped] standard={len(buckets['standard'])}")


def _add_asset_and_wiki_auto(buckets, seen, cap: int, seed: int) -> None:
    from datasets import load_dataset

    # ASSET (human crowdsourced simplifications)
    asset = load_dataset("facebook/asset")
    for split_name in asset.keys():
        for ex in asset[split_name]:
            orig = ex.get("original", "")
            for simp in (ex.get("simplifications") or [])[:4]:
                ratio = length_ratio(orig, simp)
                _add_pair(buckets, seen, "simple", orig, simp, cap)
                if 0.45 <= ratio <= 0.80:
                    _add_pair(buckets, seen, "shorten", orig, simp, cap)
                if 0.48 <= ratio <= 0.82 and _no_new_entities(simp, orig):
                    _add_pair(buckets, seen, "expand", simp, orig, cap)
    print(
        f"[asset] simple={len(buckets['simple'])}, shorten={len(buckets['shorten'])}, "
        f"expand={len(buckets['expand'])}"
    )

    # GEM/wiki_auto_asset_turk (483k real human Wikipedia <-> Simple English pairs!)
    wiki = load_dataset("GEM/wiki_auto_asset_turk")["train"]
    rng = random.Random(seed)
    idxs = list(range(len(wiki)))
    rng.shuffle(idxs)

    for i in idxs:
        ex = wiki[i]
        src = ex.get("source", "")
        tgt = ex.get("target", "")
        if not src or not tgt:
            continue
        ratio = length_ratio(src, tgt)
        ov = word_overlap(src, tgt)
        if ov < 0.15 or ov > 0.85:
            continue

        if ratio <= 0.92 and len(buckets["simple"]) < cap:
            _add_pair(buckets, seen, "simple", src, tgt, cap)
        if 0.45 <= ratio <= 0.78 and ov >= 0.28 and len(buckets["shorten"]) < cap:
            _add_pair(buckets, seen, "shorten", src, tgt, cap)
        # Reversed pairs must NOT introduce new proper nouns/numbers (prevents hallucination!).
        if 0.50 <= ratio <= 0.82 and ov >= 0.35 and len(buckets["expand"]) < cap and _no_new_entities(tgt, src):
            _add_pair(buckets, seen, "expand", tgt, src, cap)
        if 0.55 <= ratio <= 0.92 and ov >= 0.35 and len(buckets["formal"]) < cap and is_formal_pair(tgt, src) and _no_new_entities(tgt, src):
            _add_pair(buckets, seen, "formal", tgt, src, cap)
        if 0.55 <= ratio <= 0.95 and ov >= 0.35 and len(buckets["academic"]) < cap and is_academic_pair(tgt, src) and _no_new_entities(tgt, src):
            _add_pair(buckets, seen, "academic", tgt, src, cap)
        if 0.15 <= ov <= 0.40 and 0.72 <= ratio <= 1.30 and len(buckets["creative"]) < cap and _no_new_entities(src, tgt):
            _add_pair(buckets, seen, "creative", src, tgt, cap)

        if all(len(buckets[m]) >= cap for m in ("simple", "shorten", "expand", "formal", "academic", "creative")):
            break

    print(
        f"[wiki_auto] simple={len(buckets['simple'])}, shorten={len(buckets['shorten'])}, "
        f"expand={len(buckets['expand'])}, formal={len(buckets['formal'])}, "
        f"academic={len(buckets['academic'])}, creative={len(buckets['creative'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% human-written MY-QUILBOT v8 dataset.")
    parser.add_argument("--per-mode", type=int, default=6000)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "training_data_v8_split"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import Dataset, DatasetDict

    cap = max(200, args.per_mode)
    buckets: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()

    _add_tapaco(buckets, seen, cap, args.seed)
    _add_mrpc_stsb_paws_qqp(buckets, seen, cap, args.seed)
    _add_asset_and_wiki_auto(buckets, seen, cap, args.seed)

    all_rows = [row for mode in MODE_PREFIXES for row in buckets[mode]]
    if not all_rows:
        raise RuntimeError("No training pairs collected.")

    splits = grouped_split(all_rows, seed=args.seed)
    ds = DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    stats = {
        "data_origin": "100% human-written public datasets (zero LLM/ChatGPT synthetic pairs)",
        "sources": [
            "community-datasets/tapaco (en)",
            "nyu-mll/glue (mrpc, stsb, capped qqp)",
            "google-research-datasets/paws (labeled_final)",
            "jfleg",
            "facebook/asset",
            "GEM/wiki_auto_asset_turk",
        ],
        "total_rows": len(all_rows),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "per_mode": dict(sorted(Counter(r["mode"] for r in all_rows).items())),
        "avg_length_ratio_by_mode": {
            mode: round(
                sum(length_ratio(r["source"], r["target"]) for r in buckets[mode]) / len(buckets[mode]),
                3,
            )
            for mode in MODE_PREFIXES
            if buckets[mode]
        },
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== v8 Pure-Human Dataset Summary ===")
    print(json.dumps(stats, indent=2))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
