import {
  ActivityIcon,
  CheckCircleIcon,
  SparkleIcon,
  WarningIcon,
} from "./components/Icons.jsx";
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

function ReadabilityGauge({ score, label }) {
  const clamped = score === null ? 0 : Math.max(0, Math.min(100, score));
  const r = 42;
  const circ = 2 * Math.PI * r;
  const offset = circ - (clamped / 100) * circ;
  const tone = score === null ? "muted" : score >= 60 ? "good" : score >= 40 ? "warn" : "bad";

  return (
    <div className={`gauge-card is-${tone}`}>
      <svg width="108" height="108" viewBox="0 0 108 108" className="gauge-svg" aria-hidden="true">
        <circle cx="54" cy="54" r={r} className="gauge-track" strokeWidth="9" fill="none" />
        <circle
          cx="54"
          cy="54"
          r={r}
          className="gauge-arc"
          strokeWidth="9"
          fill="none"
          strokeDasharray={circ}
          strokeDashoffset={score === null ? circ : offset}
        />
      </svg>
      <div className="gauge-center">
        <strong>{score === null ? "–" : score}</strong>
        <span>Flesch</span>
      </div>
      <div className="gauge-copy">
        <small className="eyebrow">Readability Score</small>
        <strong>{label}</strong>
        <p className="muted">
          {score === null
            ? "Add a sentence on the left to score readability, rhythm, and clichés."
            : score >= 70
              ? "Clear and effortless for almost any reader."
              : score >= 50
                ? "Balanced clarity — typical for articles and essays."
                : "Dense phrasing — try simplifying long sentences."}
        </p>
      </div>
    </div>
  );
}

export default function Stats({ text, onSendToParaphrase, onReplaceText }) {
  const list = text.toLowerCase().match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)*/gu) ?? [];
  const n = list.length;
  const rawSentences = splitSentences(text);
  const sentences = rawSentences.length;
  const score = n && sentences ? Math.round(206.835 - 1.015 * (n / sentences) - 84.6 * (list.reduce((sum, w) => sum + syllables(w), 0) / n)) : null;
  const readabilityLabel = score === null ? "Waiting for text" : LABELS.find(([min]) => score >= min)[1];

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
    ["Avg / sentence", sentences ? `${(n / sentences).toFixed(1)} w` : "0"],
    ["Reading", minutes(n, 238)], ["Speaking", minutes(n, 150)],
  ];

  const coachItems = [
    {
      title: `Long sentences (>25w)`,
      value: longSentences.length,
      warn: longSentences.length > 0,
      note: longSentences.length ? "Try splitting long clauses for easier reading." : "Great sentence pacing.",
      icon: ActivityIcon,
    },
    {
      title: "Passive voice",
      value: passiveMatches.length,
      warn: passiveMatches.length > 0,
      note: passiveMatches.length ? passiveMatches.slice(0, 3).join(" · ") : "Active, direct voice.",
      icon: WarningIcon,
    },
    {
      title: "Filler words",
      value: fillerHits.reduce((s, [, c]) => s + c, 0),
      warn: fillerHits.length > 0,
      note: fillerHits.length ? fillerHits.slice(0, 4).map(([w, c]) => `${w} (${c})`).join(", ") : "Crisp, filler-free phrasing.",
      icon: SparkleIcon,
    },
    {
      title: "AI clichés / fluff",
      value: cliches.reduce((s, h) => s + h.count, 0),
      warn: cliches.length > 0,
      note: cliches.length ? cliches.slice(0, 3).map((h) => `${h.phrase} (${h.count})`).join(", ") : "No robotic stock phrases.",
      icon: WarningIcon,
    },
    {
      title: "Rhythm variety",
      value: burstiness ? `σ=${burstiness.stdDev}` : "–",
      warn: Boolean(burstiness && burstiness.stdDev < 3.5),
      note: burstiness ? burstiness.label : "Need 2+ sentences to measure.",
      icon: ActivityIcon,
    },
    {
      title: "Repeated starters",
      value: starters.length,
      warn: starters.length > 0,
      note: starters.length ? starters.map(([w, c]) => `“${w}” (${c}×)`).join(", ") : "Varied sentence openings.",
      icon: CheckCircleIcon,
    },
  ];

  return (
    <section className="stats-panel">
      <ReadabilityGauge score={score} label={readabilityLabel} />

      <dl className="kpi-grid">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>

      <div className="subhead">
        <h3>Writing &amp; Naturalness Coach</h3>
        <span className="chip-subtle">100% client-side</span>
      </div>
      <div className="coach-grid">
        {coachItems.map(({ title, value, warn, note, icon: Icon }) => (
          <div key={title} className={`coach-card${warn ? " warn" : " ok"}`}>
            <div className="coach-top">
              <Icon width={14} height={14} />
              <span className="coach-val">{value}</span>
            </div>
            <strong>{title}</strong>
            <small>{note}</small>
          </div>
        ))}
      </div>

      {concise.length > 0 && (
        <>
          <h3 className="section-label">Conciseness Fixes</h3>
          <ul className="coach-list">
            {concise.map(({ phrase, replacement }) => (
              <li key={phrase}>
                <span>Replace <del>{phrase}</del> → <strong>{replacement}</strong></span>
                {onReplaceText && (
                  <button className="btn-soft" onClick={() => onReplaceText(applyPhraseReplacement(text, phrase, replacement))}>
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
          <h3 className="section-label">Long Sentences</h3>
          <ul className="coach-list">
            {longSentences.slice(0, 3).map((s, i) => (
              <li key={i}>
                <small>{s.words} words</small>
                <span>{s.text.length > 140 ? `${s.text.slice(0, 140)}…` : s.text}</span>
                {onSendToParaphrase && (
                  <button className="btn-soft" onClick={() => onSendToParaphrase(s.text)}>
                    Shorten in Paraphraser
                  </button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}

      <div className="repeated-box">
        <span className="eyebrow">Repeated words</span>
        <div className="chip-row">
          {top.length
            ? top.map(([w, c]) => <span key={w} className="word-chip">{w} <b>{c}</b></span>)
            : <span className="muted">No repeated words yet.</span>}
        </div>
      </div>
    </section>
  );
}
