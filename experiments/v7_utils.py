"""Shared stdlib-only helpers for the MY-QUILBOT v7 multi-mode T5 pipeline."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

MODE_PREFIXES: dict[str, str] = {
    "standard": "paraphrase: ",
    "fluency": "fluency: ",
    "formal": "formal: ",
    "academic": "academic: ",
    "simple": "simple: ",
    "creative": "creative: ",
    "expand": "expand: ",
    "shorten": "shorten: ",
}

META_FILENAME = "my_quilbot_meta.json"

_CONTRACTIONS_RE = re.compile(
    r"\b(?:i['’]m|i['’]ve|i['’]ll|i['’]d|don['’]t|doesn['’]t|didn['’]t|"
    r"can['’]t|won['’]t|wouldn['’]t|shouldn['’]t|couldn['’]t|"
    r"isn['’]t|aren['’]t|wasn['’]t|weren['’]t|haven['’]t|hasn['’]t|hadn['’]t|"
    r"it['’]s|that['’]s|there['’]s|we['’]re|they['’]re|you['’]re|gonna|wanna|kinda|sorta)\b",
    re.I,
)
_INFORMAL_SLANG_RE = re.compile(
    r"\b(?:gonna|wanna|kinda|sorta|gotta|lol|omg|btw|idk|yeah|yep|nope|cool|awesome|super|stuff|things|tons|pretty\s+much)\b",
    re.I,
)
_FIRST_SECOND_RE = re.compile(r"\b(?:i|me|my|myself|you|your|yours|we|us|our|let['’]s)\b", re.I)
_TOKEN_RE = re.compile(r"[\w]+(?:'[\w]+)?")


def normalize_text(text: str) -> str:
    """Case-insensitive alphanumeric fingerprint for deduping and grouping."""
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def word_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def word_overlap(a: str, b: str) -> float:
    w1, w2 = set(word_tokens(a)), set(word_tokens(b))
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / len(w1 | w2)


def length_ratio(source: str, target: str) -> float:
    src_len = len(word_tokens(source))
    tgt_len = len(word_tokens(target))
    if src_len == 0:
        return 0.0
    return tgt_len / src_len


def avg_word_length(text: str) -> float:
    toks = word_tokens(text)
    if not toks:
        return 0.0
    return sum(len(t) for t in toks) / len(toks)


def has_contractions_or_slang(text: str) -> bool:
    return bool(_CONTRACTIONS_RE.search(text or "") or _INFORMAL_SLANG_RE.search(text or ""))


def is_clean_pair(source: str, target: str, min_words: int = 3, max_words: int = 80) -> bool:
    """Reject blank, identical, truncated, or extreme-drift training pairs."""
    s = (source or "").strip()
    t = (target or "").strip()
    if not s or not t:
        return False
    if normalize_text(s) == normalize_text(t):
        return False
    sn = len(word_tokens(s))
    tn = len(word_tokens(t))
    if not (min_words <= sn <= max_words and min_words <= tn <= max_words):
        return False
    # Reject URLs or obvious markup artifacts
    if "http://" in s or "https://" in s or "http://" in t or "https://" in t:
        return False
    ratio = tn / sn
    return 0.35 <= ratio <= 2.25


def is_formal_pair(source: str, target: str) -> bool:
    """True when target reads noticeably more formal than source."""
    if not target.strip() or target.strip().endswith("?"):
        return False
    if has_contractions_or_slang(target):
        return False
    if has_contractions_or_slang(source):
        return True
    # Higher average word length without blowing up sentence length
    return avg_word_length(target) >= avg_word_length(source) + 0.45 and 0.8 <= length_ratio(source, target) <= 1.35


def is_academic_pair(source: str, target: str) -> bool:
    """True when target resembles objective, formal scholarly prose."""
    if target.strip().endswith(("?", "!")):
        return False
    if has_contractions_or_slang(target) or _FIRST_SECOND_RE.search(target):
        return False
    toks = word_tokens(target)
    if len(toks) < 8:
        return False
    return avg_word_length(target) >= max(5.0, avg_word_length(source) + 0.35)


def format_prefixed_input(mode: str, text: str) -> str:
    prefix = MODE_PREFIXES.get(mode, MODE_PREFIXES["standard"])
    return prefix + (text or "").strip()


def grouped_split(
    rows: list[dict],
    val_frac: float = 0.075,
    test_frac: float = 0.075,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split rows into train/validation/test grouped by normalized source sentence.

    Prevents leakage when the same source sentence appears across multiple modes
    or paraphrases.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = normalize_text(row["source"])
        if key:
            groups[key].append(row)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n = len(keys)
    test_n = max(1, round(n * test_frac)) if n >= 3 else 0
    val_n = max(1, round(n * val_frac)) if n >= 3 else 0
    if test_n + val_n >= n:
        test_n = 1 if n >= 3 else 0
        val_n = 1 if n >= 2 else 0

    test_keys = set(keys[:test_n])
    val_keys = set(keys[test_n : test_n + val_n])

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for key in keys:
        if key in test_keys:
            bucket = "test"
        elif key in val_keys:
            bucket = "validation"
        else:
            bucket = "train"
        splits[bucket].extend(groups[key])

    for split_rows in splits.values():
        rng.shuffle(split_rows)
    return splits


def write_model_meta(model_dir: str | Path, base_model: str, version: int = 7) -> Path:
    path = Path(model_dir) / META_FILENAME
    payload = {
        "version": version,
        "mode_prefixes": True,
        "base_model": base_model,
        "prefixes": MODE_PREFIXES,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_model_meta(model_dir: str | Path) -> dict | None:
    path = Path(model_dir) / META_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None
