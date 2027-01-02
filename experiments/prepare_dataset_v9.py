"""Build the OpenQuil v9 100% HUMAN-WRITTEN multi-mode dataset.

Directly addresses every real weakness observed in v8 live tests by enforcing strict
quality filters ON THE TRAINING DATA ITSELF (not just at inference time):
  - preserves_negation(): blocks polarity flips ("not delayed" -> "delayed")
  - preserves_discourse(): blocks contrast <-> cause flips ("Despite" -> "due to")
  - preserves_numbers(): keeps years/numbers intact (strict on all modes; years on shorten)
  - proper_noun_retention(): stops dropping people, clubs, and places
  - no_new_entities(): reuses backend/main.py:introduces_new_entities() across ALL modes
  - no_grammar_slips(): rejects repeated words, bad aux+-ing, broken punctuation, stray brackets
  - Sharper per-mode length/overlap separation (expand 1.18-1.80, shorten 0.48-0.82,
    standard rejects near-identity copies so it actively rewrites!)

Zero third-party LLM/ChatGPT synthetic pairs — strictly open human-written corpora:
  - community-datasets/tapaco (en)
  - nyu-mll/glue (mrpc, stsb, capped qqp)
  - google-research-datasets/paws (labeled_final)
  - jfleg
  - facebook/asset
  - GEM/wiki_auto_asset_turk

Usage:
  backend\\.venv\\Scripts\\python.exe experiments\\prepare_dataset_v9.py --per-mode 5500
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
    avg_word_length,
    grouped_split,
    is_academic_pair,
    is_clean_pair,
    is_formal_pair,
    length_ratio,
    normalize_text,
    word_overlap,
)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|neither|nor|cannot|"
    r"won['’]t|don['’]t|doesn['’]t|didn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"can['’]t|couldn['’]t|shouldn['’]t|wouldn['’]t|hasn['’]t|haven['’]t|hadn['’]t)\b",
    re.I,
)
_CONTRAST_RE = re.compile(
    r"\b(?:despite|in spite of|although|though|even though|however|nevertheless|nonetheless|whereas|yet)\b",
    re.I,
)
_CAUSE_RE = re.compile(
    r"\b(?:because|due to|owing to|therefore|thus|consequently|as a result)\b",
    re.I,
)
_BAD_AUX_ING_RE = re.compile(
    r"\b(?:has|have|had)\s+(?:preparing|going|doing|making|taking|working|playing|running|"
    r"looking|trying|using|coming|getting|moving|staying|leaving|waiting|hoping|planning|"
    r"expecting|starting|ending|building|facing|helping|giving|showing|seeking|calling)\b",
    re.I,
)
_REPEATED_WORD_RE = re.compile(r"\b(?!had\s+had\b|that\s+that\b)([a-z]{2,})\s+\1\b", re.I)
_DOUBLE_CONJ_RE = re.compile(r"\b(?:and|but|or|so)\s+(?:and|but|or|so)\b", re.I)
_BAD_PUNCT_RE = re.compile(r",\s*[.,;:]|[.;:]\s*,|\(\s*\)|\[\s*\]|\(\s*\]")
_CONTRACTIONS_RE = re.compile(r"(?:['’](?:m|re|ve|ll|d|s)|n['’]t)\b", re.I)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_YEAR_RE = re.compile(r"\b(?:1[89]|20)\d{2}\b")
_CAP_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]*\b")


def _no_new_entities(source: str, target: str) -> bool:
    import main as backend_main

    return not backend_main.introduces_new_entities(source, target)


def detokenize(text: str) -> str:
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
    return s.strip()


def preserves_negation(source: str, target: str) -> bool:
    return bool(_NEGATION_RE.search(source)) == bool(_NEGATION_RE.search(target))


def preserves_discourse(source: str, target: str) -> bool:
    oc = bool(_CONTRAST_RE.search(source))
    cc = bool(_CONTRAST_RE.search(target))
    oa = bool(_CAUSE_RE.search(source))
    ca = bool(_CAUSE_RE.search(target))
    if oc and not cc:
        return False
    if oa and not oc and ca and not cc:
        return True
    if oa and not oc and cc and not ca:
        return False
    return True


def preserves_numbers(source: str, target: str, years_only: bool = False) -> bool:
    pat = _YEAR_RE if years_only else _NUM_RE
    s_nums = set(pat.findall(source))
    if not s_nums:
        return True
    t_nums = set(pat.findall(target))
    return s_nums.issubset(t_nums)


def proper_noun_retention(source: str, target: str) -> float:
    clean = _CONTRACTIONS_RE.sub("", source)
    nouns = set()
    for m in _CAP_RE.finditer(clean):
        word = m.group(0)
        if word == "I":
            continue
        before = clean[: m.start()]
        if not before.strip() or re.search(r"[.!?\n][\"'“‘([]*\s*$", before):
            continue
        nouns.add(word.lower())
    if not nouns:
        return 1.0
    t_lower = target.lower()
    return sum(1 for n in nouns if n in t_lower) / len(nouns)


def passes_v9_guards(mode: str, source: str, target: str) -> bool:
    if mode != "fluency":
        if not preserves_negation(source, target):
            return False
        if not preserves_discourse(source, target):
            return False
        if not preserves_numbers(source, target, years_only=(mode == "shorten")):
            return False
        min_noun = 0.70 if mode == "shorten" else 0.85
        if proper_noun_retention(source, target) < min_noun:
            return False
    if _BAD_AUX_ING_RE.search(target) and not _BAD_AUX_ING_RE.search(source):
        return False
    if _REPEATED_WORD_RE.search(target) and not _REPEATED_WORD_RE.search(source):
        return False
    if _DOUBLE_CONJ_RE.search(target) and not _DOUBLE_CONJ_RE.search(source):
        return False
    if _BAD_PUNCT_RE.search(target):
        return False
    if not _no_new_entities(source, target):
        return False
    return True


def _add_pair(
    buckets,
    seen,
    rejected: Counter,
    mode: str,
    source: str,
    target: str,
    cap: int,
    min_words: int = 3,
) -> bool:
    if len(buckets[mode]) >= cap:
        return False
    s = detokenize(source)
    t = detokenize(target)
    if not is_clean_pair(s, t, min_words=min_words, max_words=65):
        return False
    # Enforce crisp non-trivial edits outside fluency/grammar mode.
    ov = word_overlap(s, t)
    ratio = length_ratio(s, t)
    if mode == "standard" and not (0.14 <= ov <= 0.60 and 0.78 <= ratio <= 1.25):
        rejected["mode_shape"] += 1
        return False
    if mode == "expand" and not (1.18 <= ratio <= 1.80 and ov >= 0.30):
        rejected["mode_shape"] += 1
        return False
    if mode == "shorten" and not (0.48 <= ratio <= 0.82 and ov >= 0.25):
        rejected["mode_shape"] += 1
        return False
    if mode == "creative" and not (0.08 <= ov <= 0.38 and 0.72 <= ratio <= 1.30):
        rejected["mode_shape"] += 1
        return False
    if mode == "formal" and not (ov <= 0.72 and 0.82 <= ratio <= 1.35):
        rejected["mode_shape"] += 1
        return False
    if mode == "academic" and not (ov <= 0.72 and 0.85 <= ratio <= 1.45):
        rejected["mode_shape"] += 1
        return False
    if mode == "simple" and not (ratio <= 0.94 and avg_word_length(t) <= avg_word_length(s) + 0.15):
        rejected["mode_shape"] += 1
        return False

    key = (mode, normalize_text(s), normalize_text(t))
    if key in seen:
        return False
    if not passes_v9_guards(mode, s, t):
        rejected[f"guard_{mode}"] += 1
        return False

    seen.add(key)
    buckets[mode].append({"mode": mode, "source": s, "target": t})
    return True


def _add_tapaco(buckets, seen, rejected: Counter, cap: int, seed: int) -> None:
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

    std_cap = int(cap * 0.35)
    cre_cap = int(cap * 0.45)
    greeting_re = re.compile(
        r"\b(?:hello|hi|hey|good morning|good evening|good afternoon|how are you|"
        r"thanks|thank you|sorry|please|bye|goodbye|welcome|nice to meet)\b",
        re.I,
    )

    for cid in cluster_ids:
        sents = clusters[cid]
        if len(sents) < 2:
            continue
        has_greeting = any(greeting_re.search(x) for x in sents)
        pairs = list(itertools.combinations(sents[:6], 2))
        rng.shuffle(pairs)
        for a, b in pairs:
            ov = word_overlap(a, b)
            min_w = 2 if has_greeting else 3
            if 0.14 <= ov <= 0.56 and len(buckets["standard"]) < std_cap:
                _add_pair(buckets, seen, rejected, "standard", a, b, std_cap, min_words=min_w)
            if 0.08 <= ov <= 0.38 and len(buckets["creative"]) < cre_cap:
                _add_pair(buckets, seen, rejected, "creative", a, b, cre_cap, min_words=min_w)
            if 0.42 <= ov <= 0.72 and is_formal_pair(a, b):
                _add_pair(buckets, seen, rejected, "formal", a, b, cap // 4, min_words=3)
            if has_greeting and len(buckets["fluency"]) < cap // 4 and 0.15 <= ov <= 0.75:
                casual_a = re.sub(r"[.!?,;:]", "", a).lower().strip()
                if casual_a and casual_a != normalize_text(b):
                    _add_pair(buckets, seen, rejected, "fluency", casual_a, b, cap // 4, min_words=2)
        if len(buckets["standard"]) >= std_cap and len(buckets["creative"]) >= cre_cap:
            break
    print(
        f"[tapaco] standard={len(buckets['standard'])}, creative={len(buckets['creative'])}, "
        f"fluency={len(buckets['fluency'])}, formal={len(buckets['formal'])}"
    )


def _add_mrpc_stsb_paws_qqp(buckets, seen, rejected: Counter, cap: int, seed: int) -> None:
    from datasets import load_dataset

    rng = random.Random(seed)

    # JFLEG FIRST so real human grammar corrections always have priority in `fluency`!
    jfleg = load_dataset("jfleg")
    for split_name in ("validation", "test"):
        for ex in jfleg[split_name]:
            src = ex.get("sentence", "")
            for corr in (ex.get("corrections") or [])[:3]:
                _add_pair(buckets, seen, rejected, "fluency", src, corr, cap, min_words=2)
    print(f"[jfleg] fluency={len(buckets['fluency'])}")

    mrpc = load_dataset("nyu-mll/glue", "mrpc")["train"]
    for ex in mrpc:
        if ex.get("label") != 1:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.18 <= ov <= 0.60:
            _add_pair(buckets, seen, rejected, "standard", s, t, cap)
        if 0.50 <= ov <= 0.85:
            _add_pair(buckets, seen, rejected, "fluency", s, t, cap)
        if 0.10 <= ov <= 0.38:
            _add_pair(buckets, seen, rejected, "creative", s, t, cap)
        if is_formal_pair(s, t):
            _add_pair(buckets, seen, rejected, "formal", s, t, cap)
        if is_academic_pair(s, t):
            _add_pair(buckets, seen, rejected, "academic", s, t, cap)

    stsb = load_dataset("nyu-mll/glue", "stsb")["train"]
    for ex in stsb:
        if float(ex.get("label", 0.0)) < 4.2:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.18 <= ov <= 0.60:
            _add_pair(buckets, seen, rejected, "standard", s, t, cap)
        if 0.08 <= ov <= 0.38:
            _add_pair(buckets, seen, rejected, "creative", s, t, cap)
        if 0.50 <= ov <= 0.84:
            _add_pair(buckets, seen, rejected, "fluency", s, t, cap)

    # PAWS is especially rich in entity/number/word-order paraphrases!
    paws = load_dataset("google-research-datasets/paws", "labeled_final")["train"]
    paws_std_cap = int(cap * 0.88)
    for ex in paws:
        if ex.get("label") != 1:
            continue
        s, t = ex["sentence1"], ex["sentence2"]
        ov = word_overlap(s, t)
        if 0.20 <= ov <= 0.60:
            _add_pair(buckets, seen, rejected, "standard", s, t, paws_std_cap)
        if 0.50 <= ov <= 0.86:
            _add_pair(buckets, seen, rejected, "fluency", s, t, cap)
        if 0.12 <= ov <= 0.38:
            _add_pair(buckets, seen, rejected, "creative", s, t, cap)
        if is_formal_pair(s, t):
            _add_pair(buckets, seen, rejected, "formal", s, t, cap)
    jfleg_done = len(buckets["fluency"])
    print(f"[mrpc+stsb+paws] standard={len(buckets['standard'])}, fluency={jfleg_done}, "
          f"creative={len(buckets['creative'])}, formal={len(buckets['formal'])}, academic={len(buckets['academic'])}")

    qqp_cap = len(buckets["standard"]) + int(cap * 0.12)
    if qqp_cap <= cap:
        qqp = load_dataset("nyu-mll/glue", "qqp")["train"]
        indices = list(range(min(len(qqp), 80000)))
        rng.shuffle(indices)
        for idx in indices:
            ex = qqp[idx]
            if ex.get("label") != 1:
                continue
            ov = word_overlap(ex["question1"], ex["question2"])
            if 0.18 <= ov <= 0.50:
                _add_pair(buckets, seen, rejected, "standard", ex["question1"], ex["question2"], min(cap, qqp_cap))
            if len(buckets["standard"]) >= min(cap, qqp_cap):
                break
    print(f"[qqp-capped] standard={len(buckets['standard'])}")


def _add_asset_and_wiki_auto(buckets, seen, rejected: Counter, cap: int, seed: int) -> None:
    from datasets import load_dataset

    asset = load_dataset("facebook/asset")
    for split_name in asset.keys():
        for ex in asset[split_name]:
            orig = ex.get("original", "")
            for simp in (ex.get("simplifications") or [])[:4]:
                ratio = length_ratio(orig, simp)
                _add_pair(buckets, seen, rejected, "simple", orig, simp, cap)
                if 0.48 <= ratio <= 0.82:
                    _add_pair(buckets, seen, rejected, "shorten", orig, simp, cap)
                if 0.55 <= ratio <= 0.84:
                    _add_pair(buckets, seen, rejected, "expand", simp, orig, cap)
    print(
        f"[asset] simple={len(buckets['simple'])}, shorten={len(buckets['shorten'])}, "
        f"expand={len(buckets['expand'])}"
    )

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
        if ov < 0.14 or ov > 0.85:
            continue

        if ratio <= 0.94 and len(buckets["simple"]) < cap:
            _add_pair(buckets, seen, rejected, "simple", src, tgt, cap)
        if 0.80 <= ratio <= 1.22 and 0.20 <= ov <= 0.58 and len(buckets["standard"]) < cap:
            _add_pair(buckets, seen, rejected, "standard", src, tgt, cap)
        if 0.48 <= ratio <= 0.82 and ov >= 0.25 and len(buckets["shorten"]) < cap:
            _add_pair(buckets, seen, rejected, "shorten", src, tgt, cap)
        if 0.55 <= ratio <= 0.84 and ov >= 0.30 and len(buckets["expand"]) < cap:
            _add_pair(buckets, seen, rejected, "expand", tgt, src, cap)
        if 0.58 <= ratio <= 0.95 and ov >= 0.30 and len(buckets["formal"]) < cap and is_formal_pair(tgt, src):
            _add_pair(buckets, seen, rejected, "formal", tgt, src, cap)
        if 0.58 <= ratio <= 0.95 and ov >= 0.30 and len(buckets["academic"]) < cap and is_academic_pair(tgt, src):
            _add_pair(buckets, seen, rejected, "academic", tgt, src, cap)
        if 0.12 <= ov <= 0.38 and 0.72 <= ratio <= 1.30 and len(buckets["creative"]) < cap:
            _add_pair(buckets, seen, rejected, "creative", src, tgt, cap)

        if all(len(buckets[m]) >= cap for m in ("standard", "simple", "shorten", "expand", "formal", "academic", "creative")):
            break

    print(
        f"[wiki_auto] standard={len(buckets['standard'])}, simple={len(buckets['simple'])}, shorten={len(buckets['shorten'])}, "
        f"expand={len(buckets['expand'])}, formal={len(buckets['formal'])}, "
        f"academic={len(buckets['academic'])}, creative={len(buckets['creative'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strict 100% human-written OpenQuil v9 dataset.")
    parser.add_argument("--per-mode", type=int, default=5500)
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "training_data_v9_split"))
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    from datasets import Dataset, DatasetDict

    cap = max(200, args.per_mode)
    buckets: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    rejected: Counter = Counter()

    _add_tapaco(buckets, seen, rejected, cap, args.seed)
    _add_mrpc_stsb_paws_qqp(buckets, seen, rejected, cap, args.seed)
    _add_asset_and_wiki_auto(buckets, seen, rejected, cap, args.seed)

    all_rows = [row for mode in MODE_PREFIXES for row in buckets[mode]]
    if not all_rows:
        raise RuntimeError("No training pairs collected.")

    splits = grouped_split(all_rows, seed=args.seed)
    ds = DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    stats = {
        "data_origin": "100% human-written public datasets with strict v9 discourse/negation/number/entity/grammar filters",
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
        "rejected_counts": dict(sorted(rejected.items())),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== OpenQuil v9 Dataset Summary ===")
    print(json.dumps(stats, indent=2))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
