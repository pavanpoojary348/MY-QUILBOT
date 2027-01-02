const ABBREVIATIONS = [
  "Dr", "Mr", "Mrs", "Ms", "Jr", "Sr", "Prof",
  "vs", "etc", "e.g", "i.e", "U.S", "U.K", "U.N",
  "Inc", "Ltd", "Co", "St",
];

// Abbreviation-aware sentence splitting matching backend/main.py.
export function splitSentences(text) {
  if (!text || !text.trim()) return [];
  let protectedText = text;
  for (const abbr of ABBREVIATIONS) {
    const escaped = abbr.replace(/\./g, "\\.");
    protectedText = protectedText.replace(new RegExp(`\\b${escaped}\\.`, "g"), `${abbr}<PERIOD>`);
  }
  return protectedText
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.replace(/<PERIOD>/g, ".").trim())
    .filter(Boolean);
}

// Percentage of distinct words changed (Jaccard distance).
export function wordChangePercent(original, rewritten) {
  const a = new Set((original || "").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []);
  const b = new Set((rewritten || "").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []);
  if (!a.size && !b.size) return 0;
  let shared = 0;
  for (const word of a) {
    if (b.has(word)) shared++;
  }
  const union = a.size + b.size - shared;
  return union ? Math.round((1 - shared / union) * 100) : 0;
}

// Escape text into a valid minimal RTF document (opens cleanly in Word, Docs, and LibreOffice).
export function buildRtf(text) {
  let body = "";
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code === 0x0d) continue;
    if (code === 0x0a) body += "\\par\n";
    else if (code === 0x5c) body += "\\\\";
    else if (code === 0x7b) body += "\\{";
    else if (code === 0x7d) body += "\\}";
    else if (code >= 0x20 && code <= 0x7e) body += text[i];
    else {
      const signed = code > 32767 ? code - 65536 : code;
      body += `\\u${signed}?`;
    }
  }
  return `{\\rtf1\\ansi\\ansicpg1252\\uc1\\deff0{\\fonttbl{\\f0\\fswiss Calibri;}}\\fs22 ${body}}`;
}

// Zero-LLM naturalness / cliché & conciseness analyzers.
const AI_CLICHES = [
  "delve into",
  "it is important to note",
  "in today's fast-paced world",
  "in today’s fast-paced world",
  "plays a crucial role",
  "underscores the importance",
  "in conclusion",
  "furthermore",
  "moreover",
  "additionally",
  "tapestry",
  "leverage",
  "seamless",
  "cutting-edge",
  "game-changer",
  "testament to",
];

export const CONCISE_REWRITES = [
  ["in order to", "to"],
  ["due to the fact that", "because"],
  ["at this point in time", "now"],
  ["make a decision", "decide"],
  ["take into consideration", "consider"],
  ["has the ability to", "can"],
  ["a large number of", "many"],
  ["in the event that", "if"],
  ["for the purpose of", "to"],
  ["in close proximity to", "near"],
];

export function findAiCliches(text) {
  const lower = (text || "").toLowerCase();
  const hits = [];
  for (const phrase of AI_CLICHES) {
    let from = 0;
    let count = 0;
    while (true) {
      const idx = lower.indexOf(phrase, from);
      if (idx === -1) break;
      count++;
      from = idx + phrase.length;
    }
    if (count > 0) hits.push({ phrase, count });
  }
  return hits;
}

export function findConciseSuggestions(text) {
  const lower = (text || "").toLowerCase();
  const hits = [];
  for (const [phrase, replacement] of CONCISE_REWRITES) {
    if (lower.includes(phrase)) hits.push({ phrase, replacement });
  }
  return hits;
}

export function applyPhraseReplacement(text, phrase, replacement) {
  const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return text.replace(new RegExp(escaped, "gi"), (match) =>
    match[0] === match[0].toUpperCase() && match[0] !== match[0].toLowerCase()
      ? replacement[0].toUpperCase() + replacement.slice(1)
      : replacement
  );
}

// Standard deviation of sentence lengths (higher = more varied, human-like rhythm).
export function sentenceBurstiness(sentences) {
  if (!sentences || sentences.length < 2) return null;
  const lengths = sentences.map((s) => s.split(/\s+/).filter(Boolean).length);
  const mean = lengths.reduce((a, b) => a + b, 0) / lengths.length;
  const variance = lengths.reduce((sum, x) => sum + (x - mean) ** 2, 0) / lengths.length;
  const stdDev = Math.sqrt(variance);
  const label = stdDev >= 6 ? "Natural variety" : stdDev >= 3.5 ? "Moderate variety" : "Flat rhythm";
  return { stdDev: Math.round(stdDev * 10) / 10, label };
}

export function repeatedSentenceStarters(sentences) {
  const counts = Object.create(null);
  for (const s of sentences || []) {
    const first = (s.match(/^\s*([\p{L}]+)/u)?.[1] || "").toLowerCase();
    if (first.length >= 2) counts[first] = (counts[first] || 0) + 1;
  }
  return Object.entries(counts)
    .filter(([, c]) => c >= 3)
    .sort((a, b) => b[1] - a[1]);
}

// English syllable estimate from vowel groups (shared with Stats.jsx & readability badge).
export function countSyllables(word) {
  return Math.max(
    1,
    ((word || "").replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").match(/[aeiouy]{1,2}/g) || []).length,
  );
}

export function fleschScore(text) {
  const list = (text || "").toLowerCase().match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)*/gu) ?? [];
  const sentences = splitSentences(text).length;
  if (!list.length || !sentences) return null;
  const totalSyllables = list.reduce((sum, w) => sum + countSyllables(w), 0);
  return Math.round(206.835 - 1.015 * (list.length / sentences) - 84.6 * (totalSyllables / list.length));
}

