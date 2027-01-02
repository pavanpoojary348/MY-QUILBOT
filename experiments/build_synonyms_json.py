"""Build a compact, frequency-ranked offline English synonym JSON from local NLTK WordNet.

Produces frontend/public/synonyms.json containing high-frequency everyday English words
with up to 8 clean single-word synonyms each — weighted heavily by WordNet corpus lemma
frequency so rare/archaic senses (like 'gibe' or 'gild') do not drown out everyday words.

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


def build_dictionary(max_words: int = 12000, max_syns: int = 8) -> dict[str, list[str]]:
  from nltk.corpus import wordnet as wn

  # Pass 1: global lemma frequency across all synsets (filters obscure/archaic words).
  global_freq: dict[str, int] = defaultdict(int)
  syn_groups: list[list[tuple[str, int]]] = []

  for synset in wn.all_synsets():
    # Track total frequency of this specific sense; skip zero-count ultra-obscure senses.
    clean_lemmas: list[tuple[str, int]] = []
    seen_in_sense: set[str] = set()
    for lem in synset.lemmas():
      name = lem.name().lower()
      if "_" in name or not CLEAN_WORD_RE.match(name) or name in seen_in_sense:
        continue
      seen_in_sense.add(name)
      cnt = lem.count()
      clean_lemmas.append((name, cnt))
      global_freq[name] += cnt

    if len(clean_lemmas) >= 2:
      syn_groups.append(clean_lemmas)

  word_freq: dict[str, int] = defaultdict(int)
  syn_scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

  for clean_lemmas in syn_groups:
    sense_total = sum(cnt for _, cnt in clean_lemmas)
    # Require at least one real corpus occurrence in the sense to reduce archaic noise.
    if sense_total == 0:
      continue

    for word, cnt in clean_lemmas:
      if word in SKIP_WORDS:
        continue
      word_freq[word] += cnt + 1
      bucket = syn_scores[word]
      for other, other_cnt in clean_lemmas:
        if other == word or other in SKIP_WORDS:
          continue
        # Only include everyday synonyms with at least 1 corpus occurrence (or shared strong sense).
        if other_cnt == 0 and global_freq[other] < 3:
          continue
        # Weight heavily by both shared-sense strength and the synonym's everyday frequency.
        bucket[other] += (cnt + 1) * 0.6 + other_cnt * 2.5 + min(global_freq[other], 40) * 0.25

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
  for sample in ("happy", "project", "schedule", "important", "team", "club", "match", "finish", "continue"):
    print(f"  {sample}: {data.get(sample, [])}")


if __name__ == "__main__":
  main()
