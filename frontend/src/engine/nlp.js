import { splitSentences } from "../utils/text.js";

export const MODE_PREFIXES = {
  standard: "paraphrase: ",
  fluency: "fluency: ",
  formal: "formal: ",
  academic: "academic: ",
  simple: "simple: ",
  creative: "creative: ",
  expand: "expand: ",
  shorten: "shorten: ",
};

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
  "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
  "he", "her", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
  "it", "its", "just", "may", "might", "more", "most", "my", "no", "not",
  "of", "on", "or", "our", "out", "over", "she", "should", "so", "some",
  "such", "than", "that", "the", "their", "them", "then", "there", "these",
  "they", "this", "those", "to", "too", "under", "up", "us", "very", "was",
  "we", "were", "what", "when", "where", "which", "while", "who", "will",
  "with", "would", "you", "your",
]);

const CONTRACTIONS_RE = /(?:['’](?:m|re|ve|ll|d|s)|n['’]t)\b/gi;

// Remove stray empty/mangled brackets produced occasionally in expand mode.
export function cleanGeneratedText(text) {
  if (!text) return "";
  let out = text
    .replace(/\s*\(\s*\]\s*\)/g, "")
    .replace(/\s*\[\s*\)\s*\]/g, "")
    .replace(/\(\s*\)/g, "")
    .replace(/\[\s*\]/g, "")
    .replace(/\(\s*([.,;:!?])/g, "$1")
    .replace(/([.,;:!?])\s*\)/g, "$1")
    .replace(/\s+([.,;:!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();

  // Drop a lone unmatched trailing '(' or leading ')'.
  if ((out.match(/\(/g) || []).length > (out.match(/\)/g) || []).length) {
    out = out.replace(/\(\s*$/, "").trim();
  }
  return out;
}

function contentWords(text) {
  const words = (text || "").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return new Set(words.filter((w) => w.length > 1 && !STOP_WORDS.has(w)));
}

export function wordOverlap(a, b) {
  const sa = contentWords(a);
  const sb = contentWords(b);
  if (!sa.size || !sb.size) return 0;
  let shared = 0;
  for (const w of sa) {
    if (sb.has(w)) shared++;
  }
  return shared / Math.max(sa.size, sb.size);
}

// Guard against invented numbers or mid-sentence capitalized proper nouns.
export function introducesNewEntities(original, candidate) {
  const origClean = (original || "").replace(CONTRACTIONS_RE, "");
  const candClean = (candidate || "").replace(CONTRACTIONS_RE, "");

  const origNums = new Set(origClean.match(/\d+(?:[.,]\d+)*/g) ?? []);
  const candNums = candClean.match(/\d+(?:[.,]\d+)*/g) ?? [];
  for (const num of candNums) {
    if (!origNums.has(num)) return true;
  }

  const origCaps = new Set();
  for (const m of origClean.matchAll(/\b[A-Z][a-zA-Z0-9'-]*\b/g)) {
    origCaps.add(m[0]);
  }
  const origLower = new Set((origClean.toLowerCase().match(/[a-z]+/g) ?? []));

  for (const m of candClean.matchAll(/\b[A-Z][a-zA-Z0-9'-]*\b/g)) {
    const word = m[0];
    const idx = m.index ?? 0;
    if (word === "I") continue;
    // Skip sentence-initial words.
    const before = candClean.slice(0, idx);
    if (!before.trim() || /[.!?\n]["'“‘([]*\s*$/.test(before)) continue;
    if (origCaps.has(word)) continue;
    // Ignore words that already appeared lowercased unless ALL-CAPS acronym.
    if (word.length > 1 && word === word.toUpperCase()) return true;
    if (!origLower.has(word.toLowerCase())) return true;
  }
  return false;
}

export function preservesFrozenWords(candidate, freezeWords = []) {
  if (!freezeWords || !freezeWords.length) return true;
  const lower = (candidate || "").toLowerCase();
  return freezeWords.every((term) => {
    const clean = term.trim().toLowerCase();
    return !clean || lower.includes(clean);
  });
}

export function scoreCandidate(original, candidate, mode, level = 2) {
  const ov = wordOverlap(original, candidate);
  const origLen = Math.max(1, (original.trim().split(/\s+/).filter(Boolean)).length);
  const candLen = Math.max(1, (candidate.trim().split(/\s+/).filter(Boolean)).length);
  const ratio = candLen / origLen;

  const targetOv = level === 1 ? 0.72 : level === 3 ? 0.30 : 0.50;
  const targetRatio = mode === "expand" ? 1.32 : mode === "shorten" ? 0.76 : 1.0;

  const ovScore = 1 - Math.min(1, Math.abs(ov - targetOv));
  const lenScore = 1 - Math.min(1, Math.abs(ratio - targetRatio));
  const changedBonus = candidate.toLowerCase().trim() === original.toLowerCase().trim() ? -0.35 : 0;

  return 0.65 * ovScore + 0.35 * lenScore + changedBonus;
}

export function pickCandidates(original, rawCandidates, mode, level = 2, freezeWords = []) {
  const seen = new Set();
  const valid = [];
  const origNorm = original.trim().toLowerCase();

  for (const raw of rawCandidates) {
    const clean = cleanGeneratedText(raw);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);

    if (introducesNewEntities(original, clean)) continue;
    if (!preservesFrozenWords(clean, freezeWords)) continue;
    valid.push(clean);
  }

  // Prefer rewrites that differ from original when available.
  const distinct = valid.filter((c) => c.toLowerCase() !== origNorm);
  const pool = distinct.length ? distinct : valid;
  if (!pool.length) {
    return { paraphrased: original.trim(), alternatives: [original.trim()], confident: false };
  }

  pool.sort((a, b) => scoreCandidate(original, b, mode, level) - scoreCandidate(original, a, mode, level));
  return {
    paraphrased: pool[0],
    alternatives: pool.slice(0, 4),
    confident: pool[0].toLowerCase() !== origNorm,
  };
}

// Preserve paragraph breaks when splitting input into { text, line } units.
export function splitParagraphLines(text) {
  const units = [];
  const lines = (text || "").split(/\r?\n/);
  lines.forEach((rawLine, lineIdx) => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;
    for (const sentence of splitSentences(trimmed)) {
      units.push({ text: sentence, line: lineIdx });
    }
  });
  return units;
}

export function joinUnits(items) {
  let out = "";
  for (let i = 0; i < items.length; i++) {
    if (i > 0) {
      const gap = Math.max(0, items[i].line - items[i - 1].line);
      out += gap > 0 ? "\n".repeat(gap) : " ";
    }
    out += items[i].text;
  }
  return out;
}

// Fast, zero-dependency extractive summarizer (runs privately in browser in <5ms).
export function extractiveSummarize(text, length = "medium", format = "paragraph") {
  const sentences = splitSentences(text);
  const allWords = (text || "").trim().split(/\s+/).filter(Boolean);
  const origWords = allWords.length;
  if (sentences.length <= 1) {
    const out = format === "bullets" && sentences.length ? `• ${sentences[0]}` : (text || "").trim();
    return {
      summary: out,
      original_words: origWords,
      summary_words: out.trim() ? out.trim().split(/\s+/).length : 0,
      mode: "extractive · browser",
    };
  }

  const ratio = length === "short" ? 0.25 : length === "long" ? 0.6 : 0.4;
  const keepCount = Math.max(1, Math.min(sentences.length, Math.round(sentences.length * ratio)));

  const freq = new Map();
  for (const s of sentences) {
    for (const w of contentWords(s)) {
      freq.set(w, (freq.get(w) || 0) + 1);
    }
  }
  const maxFreq = Math.max(1, ...freq.values());

  const scored = sentences.map((s, idx) => {
    const words = [...contentWords(s)];
    const contentScore = words.length
      ? words.reduce((sum, w) => sum + (freq.get(w) || 0) / maxFreq, 0) / Math.sqrt(words.length)
      : 0;
    const positionBoost = idx === 0 ? 0.22 : idx === sentences.length - 1 ? 0.08 : 0;
    return { idx, text: s, score: contentScore + positionBoost };
  });

  const chosen = scored
    .sort((a, b) => b.score - a.score)
    .slice(0, keepCount)
    .sort((a, b) => a.idx - b.idx)
    .map((x) => x.text);

  const summary = format === "bullets" ? chosen.map((s) => `• ${s}`).join("\n") : chosen.join(" ");
  return {
    summary,
    original_words: origWords,
    summary_words: summary.trim() ? summary.trim().split(/\s+/).length : 0,
    mode: "extractive · browser",
  };
}

// Compact offline synonym map for instant clicks; users also get v8 sentence alternatives.
const MINI_THESAURUS = {
  happy: ["glad", "pleased", "cheerful", "content", "delighted"],
  sad: ["unhappy", "sorrowful", "downcast", "gloomy", "upset"],
  good: ["strong", "solid", "positive", "effective", "favorable"],
  bad: ["poor", "weak", "unfavorable", "flawed", "negative"],
  big: ["large", "major", "substantial", "significant", "broad"],
  small: ["compact", "minor", "modest", "brief", "tiny"],
  fast: ["quick", "rapid", "swift", "prompt", "speedy"],
  slow: ["gradual", "steady", "unhurried", "delayed"],
  important: ["key", "essential", "vital", "crucial", "significant"],
  help: ["assist", "support", "aid", "guide", "enable"],
  make: ["create", "build", "produce", "form", "craft"],
  show: ["display", "reveal", "demonstrate", "indicate", "present"],
  use: ["apply", "employ", "utilize", "adopt"],
  start: ["begin", "launch", "open", "initiate"],
  finish: ["complete", "conclude", "end", "wrap up"],
  finished: ["completed", "concluded", "wrapped up", "ended"],
  change: ["adjust", "modify", "revise", "alter", "update"],
  improve: ["enhance", "strengthen", "refine", "upgrade", "boost"],
  problem: ["issue", "challenge", "difficulty", "concern", "obstacle"],
  result: ["outcome", "effect", "finding", "consequence"],
  results: ["outcomes", "effects", "findings", "consequences"],
  clear: ["plain", "direct", "lucid", "obvious", "distinct"],
  easy: ["simple", "straightforward", "effortless", "manageable"],
  hard: ["difficult", "demanding", "challenging", "tough"],
  many: ["numerous", "several", "multiple", "various"],
  team: ["group", "crew", "staff", "unit"],
  ahead: ["early", "before", "in advance"],
  schedule: ["timeline", "plan", "deadline", "timetable"],
  final: ["end", "last", "ultimate", "finished"],
  decided: ["chose", "opted", "resolved", "agreed"],
  continue: ["proceed", "keep going", "carry on", "persist"],
  heavy: ["intense", "severe", "thick", "strong"],
  delayed: ["postponed", "pushed back", "held up", "deferred"],
  new: ["fresh", "recent", "novel", "updated"],
  old: ["earlier", "former", "previous", "aging"],
  give: ["provide", "offer", "supply", "deliver"],
  get: ["obtain", "receive", "gain", "acquire"],
  need: ["require", "call for", "demand"],
  think: ["believe", "consider", "feel", "view"],
  work: ["operate", "function", "perform", "collaborate"],
  often: ["frequently", "regularly", "commonly", "repeatedly"],
  however: ["nevertheless", "yet", "still", "nonetheless"],
  because: ["since", "as", "given that"],
  despite: ["in spite of", "regardless of", "notwithstanding"],
  very: ["quite", "especially", "remarkably", "highly"],
  really: ["truly", "genuinely", "notably", "quite"],
};

export function localSynonyms(word) {
  const key = (word || "").toLowerCase().replace(/^[^\p{L}]+|[^\p{L}]+$/gu, "");
  return MINI_THESAURUS[key] ?? [];
}
