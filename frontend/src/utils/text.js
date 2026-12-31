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
