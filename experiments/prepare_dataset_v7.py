"""Build the MY-QUILBOT v7 multi-mode seq2seq training dataset.

Produces train/validation/test splits grouped by normalized source sentence
(zero leakage across modes) with control-prefix tasks:
  standard (paraphrase:), fluency, formal, academic, simple, creative, expand, shorten

Usage:
  python experiments/prepare_dataset_v7.py
  python experiments/prepare_dataset_v7.py --per-mode 8000 --output-dir training_data_v7_split
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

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


def _parse_paraphrases(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            return []
    return []


def _add_pair(buckets, seen, mode: str, source: str, target: str, cap: int) -> bool:
    if len(buckets[mode]) >= cap:
        return False
    if not is_clean_pair(source, target):
        return False
    key = (mode, normalize_text(source), normalize_text(target))
    if key in seen:
        return False
    seen.add(key)
    buckets[mode].append({"mode": mode, "source": source.strip(), "target": target.strip()})
    return True


def _load_optional(label: str, loader):
    try:
        return loader()
    except Exception as exc:
        print(f"[warn] Skipping optional dataset {label}: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MY-QUILBOT v7 multi-mode dataset.")
    parser.add_argument("--per-mode", type=int, default=8000, help="Maximum examples per mode.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "training_data_v7_split"),
        help="Destination directory for HF DatasetDict.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import Dataset, DatasetDict, load_dataset

    cap = max(100, args.per_mode)
    buckets: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()

    # 1. QQP (questions) -> standard
    qqp = _load_optional("nyu-mll/glue:qqp", lambda: load_dataset("nyu-mll/glue", "qqp")["train"])
    if qqp is not None:
        qqp_cap = cap // 2
        for ex in qqp:
            if ex.get("label") == 1:
                ov = word_overlap(ex["question1"], ex["question2"])
                if 0.15 <= ov <= 0.48:
                    _add_pair(buckets, seen, "standard", ex["question1"], ex["question2"], qqp_cap)
            if len(buckets["standard"]) >= qqp_cap:
                break
        print(f"[qqp] standard={len(buckets['standard'])}")

    # 2. PAWS (adversarial high-overlap true paraphrases) -> fluency & standard
    paws = _load_optional(
        "google-research-datasets/paws:labeled_final",
        lambda: load_dataset("google-research-datasets/paws", "labeled_final")["train"],
    )
    if paws is not None:
        for ex in paws:
            if ex.get("label") != 1:
                continue
            s, t = ex["sentence1"], ex["sentence2"]
            ov = word_overlap(s, t)
            if 0.45 <= ov <= 0.80:
                _add_pair(buckets, seen, "fluency", s, t, cap // 2)
            elif 0.20 <= ov < 0.45:
                _add_pair(buckets, seen, "standard", s, t, cap)
            if len(buckets["fluency"]) >= cap // 2 and len(buckets["standard"]) >= cap:
                break
        print(f"[paws] standard={len(buckets['standard'])}, fluency={len(buckets['fluency'])}")

    # 3. ASSET (human text simplification) -> simple & shorten
    asset = _load_optional("facebook/asset", lambda: load_dataset("facebook/asset"))
    if asset is not None:
        for split_name in asset.keys():
            for ex in asset[split_name]:
                orig = ex.get("original", "")
                simps = ex.get("simplifications") or []
                for simp in simps[:3]:
                    _add_pair(buckets, seen, "simple", orig, simp, cap)
                    if length_ratio(orig, simp) <= 0.82:
                        _add_pair(buckets, seen, "shorten", orig, simp, cap // 2)
        print(f"[asset] simple={len(buckets['simple'])}, shorten={len(buckets['shorten'])}")

    # 4. WikiAuto (large Wikipedia -> Simple English Wikipedia) -> simple
    if len(buckets["simple"]) < cap:
        wiki_auto = _load_optional(
            "chaojiang06/wiki_auto",
            lambda: load_dataset("chaojiang06/wiki_auto", "part_1")["train"],
        )
        if wiki_auto is not None:
            for ex in wiki_auto:
                normal = ex.get("normal_sentence") or ex.get("source") or ""
                simple = ex.get("simple_sentence") or ex.get("target") or ""
                if length_ratio(normal, simple) <= 1.05:
                    _add_pair(buckets, seen, "simple", normal, simple, cap)
                if len(buckets["simple"]) >= cap:
                    break
            print(f"[wiki_auto] simple={len(buckets['simple'])}")

    # 5. Optional GYAFC formality mirror -> formal
    for cfg in ("gyafc_fr", "gyafc_em"):
        if len(buckets["formal"]) >= cap:
            break
        gyafc = _load_optional(
            f"RUCAIBox/Style-Transfer:{cfg}",
            lambda c=cfg: load_dataset("RUCAIBox/Style-Transfer", c)["train"],
        )
        if gyafc is None:
            continue
        for ex in gyafc:
            src = ex.get("source") or ex.get("src") or ex.get("informal") or ""
            tgt = ex.get("target") or ex.get("tgt") or ex.get("formal") or ""
            _add_pair(buckets, seen, "formal", src, tgt, cap)
            if len(buckets["formal"]) >= cap:
                break
        print(f"[gyafc:{cfg}] formal={len(buckets['formal'])}")

    # 6. humarin/chatgpt-paraphrases (multi-reference!) -> fills all remaining modes
    chatgpt = _load_optional(
        "humarin/chatgpt-paraphrases",
        lambda: load_dataset("humarin/chatgpt-paraphrases")["train"],
    )
    if chatgpt is not None:
        for ex in chatgpt:
            orig = ex.get("text", "")
            category = ex.get("category", "")
            paras = _parse_paraphrases(ex.get("paraphrases"))
            if not orig or not paras:
                continue

            for para in paras:
                ov = word_overlap(orig, para)
                ratio = length_ratio(orig, para)

                if category == "sentence" and 0.15 <= ov <= 0.45:
                    _add_pair(buckets, seen, "standard", orig, para, cap)
                if 0.45 <= ov <= 0.78:
                    _add_pair(buckets, seen, "fluency", orig, para, cap)
                if 0.08 <= ov <= 0.30:
                    _add_pair(buckets, seen, "creative", orig, para, cap)
                if 0.45 <= ratio <= 0.80 and 0.10 <= ov <= 0.65:
                    _add_pair(buckets, seen, "shorten", orig, para, cap)
                    # Bidirectional pair: concise -> elaborated teaches expand mode cleanly.
                    _add_pair(buckets, seen, "expand", para, orig, cap)
                if 1.25 <= ratio <= 1.85 and 0.10 <= ov <= 0.65:
                    _add_pair(buckets, seen, "expand", orig, para, cap)
                if is_formal_pair(orig, para):
                    _add_pair(buckets, seen, "formal", orig, para, cap)
                if is_academic_pair(orig, para):
                    _add_pair(buckets, seen, "academic", orig, para, cap)
                if ratio <= 0.90 and len(buckets["simple"]) < cap:
                    _add_pair(buckets, seen, "simple", orig, para, cap)

            if all(len(buckets[m]) >= cap for m in MODE_PREFIXES):
                break
        print("[chatgpt-paraphrases] mining complete")

    all_rows = [row for mode in MODE_PREFIXES for row in buckets[mode]]
    if not all_rows:
        raise RuntimeError("No training pairs were collected. Check internet/Hugging Face access.")

    splits = grouped_split(all_rows, seed=args.seed)
    ds = DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    stats = {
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

    print("\n=== v7 Dataset Summary ===")
    print(json.dumps(stats, indent=2))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
