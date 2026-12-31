import {
  applyPhraseReplacement,
  findAiCliches,
  findConciseSuggestions,
  repeatedSentenceStarters,
  sentenceBurstiness,
  splitSentences,
} from "./utils/text.js";

const STOP = new Set("a an and are as at be but by for from had has have he her his i if in is it its my not of on or our she so that the their them there they this to was we were will with you your".split(" "));
const LABELS = [[90, "Very Easy"], [80, "Easy"], [70, "Fairly Easy"], [60, "Standard"], [50, "Fairly Difficult"], [30, "Difficult"], [-Infinity, "Very Difficult"]];
const FILLERS = new Set(["very", "really", "just", "actually", "basically", "literally", "extremely", "quite", "rather", "somewhat", "simply", "clearly"]);
const ADJECTIVE_PARTICIPLES = new Set([
  "tired", "excited", "interested", "bored", "worried", "confused", "pleased", "surprised",
  "married", "scared", "annoyed", "prepared", "satisfied", "relaxed", "amazed", "crowded",
  "complicated", "detailed", "advanced", "limited", "related", "connected", "located",
  "focused", "committed", "dedicated", "organized", "balanced", "qualified", "experienced",
  "determined", "involved", "concerned", "convinced",
]);
const PASSIVE_RE = /\b(?:am|is|are|was|were|be|been|being)\s+(?:[a-z]+ed|broken|built|chosen|cut|done|drawn|driven|eaten|forgotten|found|given|grown|held|hidden|hit|kept|known|left|lost|made|met|paid|proven|put|read|ridden|risen|said|seen|sent|set|shaken|shown|sold|spent|spoken|stolen|sworn|taken|taught|thought|thrown|told|torn|understood|worn|woven|written)\b/gi;

// English syllable estimate from vowel groups.
const syllables = (w) => Math.max(1, (w.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").match(/[aeiouy]{1,2}/g) || []).length);
const minutes = (n, wpm) => `${Math.floor(n / wpm)}m ${Math.round(((n % wpm) / wpm) * 60)}s`;

export default function Stats({ text, onSendToParaphrase, onReplaceText }) {
  const list = text.toLowerCase().match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)*/gu) ?? [];
  const n = list.length;
  const rawSentences = splitSentences(text);
  const sentences = rawSentences.length;
  const score = n && sentences ? Math.round(206.835 - 1.015 * (n / sentences) - 84.6 * (list.reduce((sum, w) => sum + syllables(w), 0) / n)) : null;

  const counts = {};
  const fillerCounts = {};
  list.forEach((w) => {
    if (FILLERS.has(w)) fillerCounts[w] = (fillerCounts[w] || 0) + 1;
    if (w.length > 1 && !STOP.has(w)) counts[w] = (counts[w] || 0) + 1;
  });
  const top = Object.entries(counts).filter(([, c]) => c > 1).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const fillerHits = Object.entries(fillerCounts).sort((a, b) => b[1] - a[1]);
  const longSentences = rawSentences
    .map((s) => ({ text: s, words: s.split(/\s+/).filter(Boolean).length }))
    .filter((s) => s.words > 25);
  const passiveMatches = (text.match(PASSIVE_RE) ?? []).filter((m) => {
    const participle = m.trim().split(/\s+/).at(-1).toLowerCase();
    return !ADJECTIVE_PARTICIPLES.has(participle);
  });
  const cliches = findAiCliches(text);
  const concise = findConciseSuggestions(text);
  const burstiness = sentenceBurstiness(rawSentences);
  const starters = repeatedSentenceStarters(rawSentences);

  const rows = [
    ["Words", n], ["Characters", text.length], ["Sentences", sentences],
    ["Paragraphs", text.split(/\n\s*\n/).filter((p) => p.trim()).length],
    ["Words per sentence", sentences ? (n / sentences).toFixed(1) : 0],
    ["Reading time", minutes(n, 238)], ["Speaking time", minutes(n, 150)],
    ["Flesch Reading Ease", score === null ? "–" : `${score} · ${LABELS.find(([min]) => score >= min)[1]}`],
  ];

  return (
    <section>
      <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>

      <h2>Writing &amp; Naturalness Coach</h2>
      <div className="coach-grid">
        <div className={`coach-card${longSentences.length ? " warn" : ""}`}>
          <strong>Long sentences (&gt;25 words): {longSentences.length}</strong>
          <small>{longSentences.length ? "Try splitting long clauses for easier reading." : "Great sentence pacing."}</small>
        </div>
        <div className={`coach-card${passiveMatches.length ? " warn" : ""}`}>
          <strong>Passive voice hits: {passiveMatches.length}</strong>
          <small>{passiveMatches.length ? passiveMatches.slice(0, 4).join(" · ") : "Active, direct voice."}</small>
        </div>
        <div className={`coach-card${fillerHits.length ? " warn" : ""}`}>
          <strong>Weak / filler words: {fillerHits.reduce((s, [, c]) => s + c, 0)}</strong>
          <small>{fillerHits.length ? fillerHits.map(([w, c]) => `${w} (${c})`).join(", ") : "Crisp, filler-free phrasing."}</small>
        </div>
        <div className={`coach-card${cliches.length ? " warn" : ""}`}>
          <strong>AI clichés / fluff: {cliches.reduce((s, h) => s + h.count, 0)}</strong>
          <small>{cliches.length ? cliches.slice(0, 4).map((h) => `${h.phrase} (${h.count})`).join(", ") : "No robotic stock phrases."}</small>
        </div>
        <div className={`coach-card${burstiness && burstiness.stdDev < 3.5 ? " warn" : ""}`}>
          <strong>Rhythm variety: {burstiness ? `${burstiness.label} (σ=${burstiness.stdDev})` : "Need 2+ sentences"}</strong>
          <small>Mix short and long sentences to avoid robotic pacing.</small>
        </div>
        <div className={`coach-card${starters.length ? " warn" : ""}`}>
          <strong>Repeated starters: {starters.length}</strong>
          <small>{starters.length ? starters.map(([w, c]) => `“${w}” (${c}×)`).join(", ") : "Varied sentence openings."}</small>
        </div>
      </div>

      {concise.length > 0 && (
        <>
          <h2>Conciseness Fixes</h2>
          <ul className="coach-list">
            {concise.map(({ phrase, replacement }) => (
              <li key={phrase}>
                <span>Replace <del>{phrase}</del> → <strong>{replacement}</strong></span>
                {onReplaceText && (
                  <button onClick={() => onReplaceText(applyPhraseReplacement(text, phrase, replacement))}>
                    Apply fix
                  </button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}

      {longSentences.length > 0 && (
        <>
          <h2>Long Sentences</h2>
          <ul className="coach-list">
            {longSentences.slice(0, 3).map((s, i) => (
              <li key={i}>
                <small>{s.words} words</small>
                <span>{s.text.length > 140 ? `${s.text.slice(0, 140)}…` : s.text}</span>
                {onSendToParaphrase && (
                  <button onClick={() => onSendToParaphrase(s.text)}>Shorten in Paraphraser</button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}

      <h2>Repeated words</h2>
      <p>{top.length ? top.map(([w, c]) => `${w} (${c})`).join(", ") : "None yet."}</p>
    </section>
  );
}
