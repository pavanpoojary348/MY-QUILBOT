"""Build a compact offline English synonym dictionary JSON from local NLTK WordNet.

Produces frontend/public/synonyms.json containing high-frequency everyday English words
with up to 6 clean single-word synonyms each (no external APIs, 100% private offline lookup).

Usage:
  backend\\.venv\\Scripts\\python.exe experiments\\build_synonyms_json.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "frontend" / "public" / "synonyms.json"
CLEAN_WORD_RE = re.compile(r"^[a-z]{3,18}$")

# Skip ultra-common function/stop words where clicking rarely wants synonym swaps.
SKIP_WORDS = {
  "the", "and", "for", "are", "but", "not", "you", "all", "can", "her", "was", "one",
  "our", "out", "has", "his", "how", "its", "may", "she", "too", "who", "did", "get",
  "had", "him", "let", "now", "say", "see", "way", "any", "into", "than", "that", "them",
  "then", "this", "very", "were", "what", "when", "with", "your", "from", "have", "here",
}


def build_dictionary(max_words: int = 12000, max_syns: int = 6) -> dict[str, list[str]]:
  from nltk.corpus import wordnet as wn

  # Track (word -> total lemma frequency score, synset-scored synonym candidates).
  word_freq: dict[str, int] = defaultdict(int)
  syn_scores: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

  for synset in wn.all_synsets():
    lemmas = synset.lemmas()
    clean_lemmas = []
    for lem in lemmas:
      name = lem.name().lower()
      if "_" in name or not CLEAN_WORD_RE.match(name):
        continue
      clean_lemmas.append((name, lem.count()))

    if len(clean_lemmas) < 2:
      continue

    for word, cnt in clean_lemmas:
      if word in SKIP_WORDS:
        continue
      word_freq[word] += cnt + 1
      # Prefer synonyms appearing in higher-frequency senses.
      sense_weight = cnt + 1
      bucket = syn_scores[word]
      for other, other_cnt in clean_lemmas:
        if other == word or other in SKIP_WORDS:
          continue
        bucket[other] += sense_weight + other_cnt

  # Pick the top max_words most-common everyday words that have at least 1 synonym.
  ranked_words = sorted(
    (w for w, score in word_freq.items() if syn_scores[w] and score >= 2),
    key=lambda w: (-word_freq[w], w),
  )[:max_words]

  result: dict[str, list[str]] = {}
  for w in ranked_words:
    syns = [
      s for s, _ in sorted(syn_scores[w].items(), key=lambda kv: (-kv[1], kv[0]))[:max_syns]
    ]
    if syns:
      result[w] = syns

  return result


def main() -> None:
  data = build_dictionary()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=True), encoding="utf-8")
  size_kb = OUT_PATH.stat().st_size / 1024
  print(f"Wrote {len(data):,} words to {OUT_PATH} ({size_kb:.1f} KB uncompressed)")
  for sample in ("happy", "project", "finished", "schedule", "important", "team", "club", "match"):
    print(f"  {sample}: {data.get(sample, [])}")


if __name__ == "__main__":
  main()
