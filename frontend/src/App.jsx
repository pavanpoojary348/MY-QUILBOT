import { useEffect, useRef, useState } from "react";
import Stats from "./Stats.jsx";
import History from "./History.jsx";
import Status from "./Status.jsx";
import { markChanges } from "./utils/diff.js";
import { buildRtf, wordChangePercent } from "./utils/text.js";

const API = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? "/api" : "http://127.0.0.1:8000")
).replace(/\/$/, "");
const LIMIT = 5000;
const SAMPLES = {
  paraphrase: "The team finished the project ahead of schedule. Everyone was happy with the final results.",
  grammar: "she go to school every days. He dont likes the new teacher.",
};

async function post(path, body) {
  let res;
  try {
    res = await fetch(API + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error(`Can’t reach the backend at ${API}. Is it running?`);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join(", ") : data.detail;
    throw new Error(detail || `Server error (${res.status})`);
  }
  return { data, engineUsed: res.headers.get("X-Rewrite-Engine") || null };
}

const MODES = ["standard", "fluency", "formal", "academic", "simple", "creative", "expand", "shorten"];
const ENGINE_OPTIONS = [
  ["auto", "Auto"],
  ["t5", "Local T5"],
  ["ollama", "Ollama (offline)"],
  ["openai_compat", "Cloud API (free)"],
];
const ENGINE_LABELS = {
  t5: "Local T5",
  ollama: "Ollama",
  openai_compat: "Cloud API",
};
const PREFS_KEY = "quillbot-prefs";
function loadPrefs() {
  try {
    const raw = JSON.parse(localStorage.getItem(PREFS_KEY));
    if (!raw || typeof raw !== "object") return {};
    return {
      style: MODES.includes(raw.style) ? raw.style : undefined,
      level: [1, 2, 3].includes(raw.level) ? raw.level : undefined,
      engine: ENGINE_OPTIONS.some(([v]) => v === raw.engine) ? raw.engine : undefined,
    };
  } catch {
    return {};
  }
}
// Character ranges of each sentence within the output, in order.
function spans(text, list) {
  let from = 0;
  return list.map((s) => {
    const start = text.indexOf(s.paraphrased, from);
    if (start === -1) return [-1, -1];
    from = start + s.paraphrased.length;
    return [start, from];
  });
}

function preserveCase(original, replacement) {
  if (!original || !replacement) return replacement;
  if (original.length > 1 && original === original.toUpperCase() && original !== original.toLowerCase()) {
    return replacement.toUpperCase();
  }
  if (original[0] === original[0].toUpperCase() && original[0] !== original[0].toLowerCase()) {
    return replacement[0].toUpperCase() + replacement.slice(1);
  }
  return replacement;
}

const words = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);
// Splits a token into leading punctuation, the word, and trailing punctuation.
const parts = (token) => token.match(/^([^\p{L}\p{N}]*)(.*?)([^\p{L}\p{N}]*)$/u).slice(1);

const HISTORY_KEY = "quillbot-history";
function loadHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_KEY));
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [mode, setMode] = useState("paraphrase");
  const [input, setInput] = useState("");
  const [result, setResult] = useState(null);
  const [output, setOutput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [picker, setPicker] = useState(null);
  const [prefs] = useState(loadPrefs);
  const [style, setStyle] = useState(prefs.style ?? "standard");
  const [level, setLevel] = useState(prefs.level ?? 2);
  const [freeze, setFreeze] = useState([]);
  const [polishGrammar, setPolishGrammar] = useState(false);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(null); // sentence being re-phrased
  const [length, setLength] = useState(2);
  const [format, setFormat] = useState("paragraph");
  const limit = mode === "summarize" || mode === "stats" ? 20000 : LIMIT;
  const [compare, setCompare] = useState(false);
  const [engine, setEngine] = useState(prefs.engine ?? "auto");
  const [engineInfo, setEngineInfo] = useState(null);
  const [engineUsed, setEngineUsed] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const [stack, setStack] = useState({ past: [], future: [] });
  const typedAt = useRef(0);
  const run = useRef(0); // ignores responses that arrive after the text or mode changed
  const lookup = useRef(0);
  const pickerRef = useRef(null);

  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(""), 2000);
    return () => clearTimeout(id);
  }, [toast]);

  useEffect(() => {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({ style, level, engine }));
    } catch {
      // Storage unavailable: preferences last for this visit only.
    }
  }, [style, level, engine]);

  useEffect(() => {
    if (!picker) return;
    const onKey = (e) => {
      if (e.key === "Escape") {
        lookup.current++;
        setPicker(null);
      }
    };
    const onPointerDown = (e) => {
      if (pickerRef.current?.contains(e.target)) return;
      if (e.target instanceof Element && e.target.closest(".word")) return;
      lookup.current++;
      setPicker(null);
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointerDown);
    };
  }, [picker]);

  function reset(nextInput) {
    run.current++;
    lookup.current++;
    setInput(nextInput);
    setResult(null);
    setOutput("");
    setError("");
    setPicker(null);
    setEngineUsed(null);
    setLoading(false);
    setBusy(null);
  }

  const frozen = freeze;
  const options = { mode: style, synonyms_level: level, freeze_words: frozen, engine, polish_grammar: polishGrammar };
  const sentences = !result || mode === "summarize" ? []
    : result.sentences ?? (mode === "grammar" ? result.changes.map((c) => ({ ...c, paraphrased: c.corrected })) : [result]);
  const fixes = mode === "grammar" ? sentences.filter((c) => c.changed) : [];

  function acceptAll() {
    edit();
    let text = "";
    const next = sentences.map((c, i) => {
      text += (i ? "\n".repeat(c.line - sentences[i - 1].line) || " " : "") + c.corrected;
      return { ...c, paraphrased: c.corrected };
    });
    setOutput(text);
    setResult({ ...result, sentences: next });
    lookup.current++;
    setPicker(null);
  }

  function setSentence(i, sentence) {
    const range = spans(output, sentences)[i];
    if (!range || range[0] === -1) return;
    edit();
    const [start, end] = range;
    setOutput(output.slice(0, start) + sentence.paraphrased + output.slice(end));
    setResult({ ...result, sentences: sentences.map((s, j) => (j === i ? sentence : s)) });
    lookup.current++;
    setPicker(null);
  }

  function cycle(i) {
    const s = sentences[i];
    const next = s.alternatives[(s.alternatives.indexOf(s.paraphrased) + 1) % s.alternatives.length];
    setSentence(i, { ...s, paraphrased: next });
  }

  async function rephrase(i) {
    const id = run.current;
    setBusy(i);
    setError("");
    try {
      const { data, engineUsed: used } = await post("/paraphrase", { text: sentences[i].original, ...options });
      if (id !== run.current) return;
      if (used) setEngineUsed(used);
      if (data.confident) setSentence(i, data);
      else setToast("No new rewrite passed the checks.");
    } catch (err) {
      if (id === run.current) setError(err.message);
    } finally {
      if (id === run.current) setBusy(null);
    }
  }

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    } catch {
      // Storage is full or blocked: history lasts for this visit only.
    }
  }, [history]);

  const snapshot = () => ({ mode, input, result, output, engineUsed });
  function remember() {
    setStack((s) => ({ past: [...s.past, snapshot()].slice(-50), future: [] }));
  }
  function restore(state) {
    reset(state.input);
    setMode(state.mode);
    setResult(state.result);
    setOutput(state.output);
    setEngineUsed(state.engineUsed ?? state.engine ?? null);
  }
  function change(nextInput) {
    typedAt.current = 0;
    remember();
    reset(nextInput);
  }
  function type(nextInput, at) {
    // One undo step per burst of typing.
    if (at - typedAt.current > 1000) remember();
    typedAt.current = at;
    reset(nextInput);
  }
  // Records an output edit and cancels any request made against the old output.
  function edit() {
    typedAt.current = 0;
    remember();
    run.current++;
    setBusy(null);
  }
  function undo() {
    const previous = stack.past.at(-1);
    if (!previous) return;
    setStack({ past: stack.past.slice(0, -1), future: [snapshot(), ...stack.future] });
    restore(previous);
  }
  function redo() {
    const [next, ...future] = stack.future;
    if (!next) return;
    setStack({ past: [...stack.past, snapshot()], future });
    restore(next);
  }

  async function submit() {
    const text = input.trim();
    change(input);
    const id = run.current;
    setLoading(true);
    const single = text.length <= 1000 && !/\n|[.!?]\s+\S/.test(text);
    const path = mode === "summarize" ? "/summarize" : mode === "grammar" ? "/grammar" : single ? "/paraphrase" : "/paraphrase-paragraph";
    try {
      const extra = mode === "summarize" ? { length: ["short", "medium", "long"][length - 1], format, engine }
        : mode === "grammar" ? { engine } : options;
      const { data, engineUsed: used } = await post(path, { text, ...extra });
      if (id !== run.current) return;
      const next = data.summary ?? data.corrected ?? data.paraphrased;
      setResult(data);
      setOutput(next);
      setEngineUsed(used);
      setHistory((h) => [{ id: Date.now(), mode, input, result: data, output: next, engine: used }, ...h].slice(0, 20));
    } catch (err) {
      if (id === run.current) setError(err.message);
    } finally {
      if (id === run.current) setLoading(false);
    }
  }

  const tokens = output.split(/(\s+)/);

  const marks = compare && result && (mode === "paraphrase" || mode === "grammar") ? markChanges(result.original, output) : null;
  let wordIndex = 0;

  async function openSynonyms(index) {
    if (picker?.index === index) {
      lookup.current++;
      setPicker(null);
      return;
    }
    const word = parts(tokens[index])[1];
    if (!word) return;
    if (mode === "paraphrase" && frozen.some((f) => f.toLowerCase().split(/\s+/).includes(word.toLowerCase()))) {
      setToast("That word is frozen.");
      return;
    }
    // Context starts after the previous sentence end or repeat of this word,
    // because the backend masks the first match.
    let start = index;
    while (start > 0) {
      const prev = tokens[start - 1];
      if (/[.!?]$/.test(prev) || prev.includes("\n") || parts(prev)[1].toLowerCase() === word.toLowerCase()) break;
      start--;
    }
    let end = index;
    while (end < tokens.length - 1 && !/[.!?]$/.test(tokens[end])) end++;
    const id = ++lookup.current;
    setPicker({ index, word, options: null });
    try {
      const { data } = await post("/synonyms", { text: tokens.slice(start, end + 1).join(""), word, engine });
      if (id === lookup.current) setPicker({ index, word, options: data.synonyms });
    } catch (err) {
      if (id === lookup.current) setPicker({ index, word, options: [], error: err.message });
    }
  }

  function replace(synonym) {
    const [lead, word, tail] = parts(tokens[picker.index]);
    const cased = preserveCase(word, synonym);
    const next = [...tokens];
    next[picker.index] = lead + cased + tail;
    edit();
    const offset = tokens.slice(0, picker.index).join("").length;
    const ranges = spans(output, sentences);
    const i = ranges.findIndex(([a, b]) => a >= 0 && offset >= a && offset < b);
    if (i >= 0) {
      const [a, b] = ranges[i];
      const updated = next.join("").slice(a, b + next[picker.index].length - tokens[picker.index].length);
      setResult({ ...result, sentences: sentences.map((s, j) => (j === i ? { ...s, paraphrased: updated } : s)) });
    }
    setOutput(next.join(""));
    setPicker(null);
  }

  function addFrozen(e) {
    if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
    e.preventDefault();
    const term = draft.trim().slice(0, 64);
    if (!term || freeze.length >= 20) return;
    if (!freeze.some((f) => f.toLowerCase() === term.toLowerCase())) setFreeze([...freeze, term]);
    setDraft("");
  }

  async function upload(e) {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (!/\.(txt|md)$/i.test(file.name)) return setToast("Only .txt and .md files are supported.");
    try {
      const text = await file.text();
      change(text.slice(0, limit));
      if (text.length > limit) setToast(`File cut to ${limit} characters.`);
    } catch {
      setToast("Couldn’t read that file.");
    }
  }

  function download(extension) {
    const blob = extension === "rtf"
      ? new Blob([buildRtf(output)], { type: "application/rtf;charset=utf-8" })
      : new Blob([output], { type: "text/plain;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `writing-assistant.${extension}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  // The sentence holding the word whose synonyms are open.
  const pickerOffset = picker ? tokens.slice(0, picker.index).join("").length : -1;
  const active = picker && mode === "paraphrase"
    ? spans(output, sentences).findIndex(([start, end]) => start >= 0 && pickerOffset >= start && pickerOffset < end)
    : -1;

  async function paste() {
    try {
      change((await navigator.clipboard.readText()).slice(0, limit));
    } catch {
      setToast("Clipboard blocked. Paste with your keyboard or long-press.");
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(output);
      setToast("Copied!");
    } catch {
      setToast("Couldn’t copy. Select the text instead.");
    }
  }

  return (
    <main>
      <header>
        <h1>AI Writing Assistant</h1>
        <div className="header-controls">
          <select
            className="engine-select"
            value={engine}
            onChange={(e) => setEngine(e.target.value)}
            aria-label="Rewrite engine"
            title="Choose offline or cloud rewrite engine"
          >
            {ENGINE_OPTIONS.map(([val, label]) => {
              const ready = val === "auto" ? null : engineInfo?.available_engines?.[val]?.ready;
              const suffix = ready === true ? " ✓" : ready === false ? " (off)" : "";
              return <option key={val} value={val}>{label}{suffix}</option>;
            })}
          </select>
          <Status api={API} onEngines={setEngineInfo} />
        </div>
      </header>
      <nav role="tablist">
        {[["paraphrase", "Paraphraser"], ["grammar", "Grammar Checker"], ["summarize", "Summarizer"], ["stats", "Readability & Stats"]].map(([key, label]) => (
          <button key={key} role="tab" aria-selected={mode === key} onClick={() => {
            if (mode === key) return;
            remember();
            setMode(key);
            reset(input);
          }}>
            {label}
          </button>
        ))}
      </nav>

      {mode === "paraphrase" && (
        <div className="options">
          <div className="actions" role="group" aria-label="Paraphrase mode">
            {MODES.map((m) => (
              <button key={m} className="pill" aria-pressed={style === m} onClick={() => setStyle(m)}>{m}</button>
            ))}
          </div>
          <label>Synonyms: {["Low", "Medium", "High"][level - 1]}
            <input type="range" min="1" max="3" value={level} onChange={(e) => setLevel(Number(e.target.value))} />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={polishGrammar} onChange={(e) => setPolishGrammar(e.target.checked)} />
            Polish grammar after paraphrasing
          </label>
          <div className="actions">
            {freeze.map((term) => (
              <button key={term} aria-label={`Unfreeze ${term}`} onClick={() => setFreeze(freeze.filter((f) => f !== term))}>{term} ×</button>
            ))}
          </div>
          <input type="text" value={draft} maxLength={64} onChange={(e) => setDraft(e.target.value)} onKeyDown={addFrozen}
            aria-label="Freeze words" placeholder="Freeze a word or phrase, then press Enter" />
        </div>
      )}

      {mode === "summarize" && (
        <div className="options">
          <div className="actions">
            {["paragraph", "bullets"].map((f) => (
              <button key={f} className="pill" aria-pressed={format === f} onClick={() => setFormat(f)}>{f}</button>
            ))}
          </div>
          <label>Length: {["Short", "Medium", "Long"][length - 1]}
            <input type="range" min="1" max="3" value={length} onChange={(e) => setLength(Number(e.target.value))} />
          </label>
        </div>
      )}

      {error && <p className="banner" role="alert">{error}</p>}

      <div className="panes">
        <section>
          <textarea value={input} maxLength={limit} aria-label="Input text"
            placeholder="Type or paste your text…" onChange={(e) => type(e.target.value, e.timeStamp)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && mode !== "stats" && !loading && input.trim()) submit();
            }} />
          <p className="count">{words(input)} words · {input.length}/{limit} characters</p>
          <div className="actions">
            <button onClick={() => change("")} disabled={!input}>Clear</button>
            <button onClick={undo} disabled={!stack.past.length}>Undo</button>
            <button onClick={redo} disabled={!stack.future.length}>Redo</button>
            <button onClick={paste}>Paste</button>
            <label className="upload">Upload .txt / .md
              <input type="file" accept=".txt,.md" onChange={upload} />
            </label>
            <button onClick={() => change(SAMPLES[mode] ?? SAMPLES.paraphrase)}>Sample Text</button>
            {mode !== "stats" && <button className="primary" onClick={submit} disabled={loading || !input.trim()}>
              {loading ? "Working…" : mode === "grammar" ? "Check grammar" : mode === "summarize" ? "Summarize" : "Paraphrase"}
            </button>}
          </div>
        </section>

        {mode === "stats" ? (
          <Stats
            text={input}
            onSendToParaphrase={(sentence) => {
              remember();
              setMode("paraphrase");
              setStyle("shorten");
              reset(sentence);
            }}
            onReplaceText={(nextText) => change(nextText)}
          />
        ) : <section aria-live="polite">
          <div className="output">
            {loading ? (
              <div aria-label="Loading">{[90, 100, 70].map((w) => <div key={w} className="skeleton" style={{ width: `${w}%` }} />)}</div>
            ) : !output ? (
              <span className="muted">Your result appears here.</span>
            ) : (
              <>
                {tokens.map((t, i) => {
                  if (/^\s*$/.test(t)) return t;
                  const k = wordIndex++;
                  return (
                    <span key={i}>
                      {marks?.removed[k] && <><del>{marks.removed[k]}</del> </>}
                      <button
                        className={`word${picker?.index === i ? " is-selected" : ""}${marks?.added.has(k) ? " added" : ""}`}
                        onClick={() => openSynonyms(i)}
                      >{t}</button>
                    </span>
                  );
                })}
                {marks?.removed[marks.total] && <> <del>{marks.removed[marks.total]}</del></>}
              </>
            )}
          </div>
          {result && (mode === "paraphrase" || mode === "grammar") && (
            <div className="actions">
              <button aria-pressed={compare} onClick={() => setCompare(true)}>Compare</button>
              <button aria-pressed={!compare} onClick={() => setCompare(false)}>Clean</button>
            </div>
          )}
          <p className="count">
            {words(output)} words · {output.length} characters{output && " · tap a word for synonyms"}
            {engineUsed && <span className="engine-tag"> · {ENGINE_LABELS[engineUsed] || engineUsed}</span>}
          </p>
          {picker && (
            <div className="picker" ref={pickerRef}>
              <strong>{picker.word}</strong>
              {picker.options === null ? <span>Finding synonyms…</span>
                : picker.error ? <span>{picker.error}</span>
                : picker.options.length === 0 ? <span>No synonyms found.</span>
                : picker.options.map((s) => <button key={s} onClick={() => replace(s)}>{s}</button>)}
              <button onClick={() => { lookup.current++; setPicker(null); }} aria-label="Close">✕</button>
              {active >= 0 && (
                <div className="actions alternatives">
                  <small>This sentence:</small>
                  {sentences[active].alternatives?.map((alt) => (
                    <button key={alt} aria-pressed={alt === sentences[active].paraphrased}
                      onClick={() => setSentence(active, { ...sentences[active], paraphrased: alt })}>{alt}</button>
                  ))}
                  <button onClick={() => rephrase(active)} disabled={busy !== null}>Re-phrase sentence</button>
                </div>
              )}
            </div>
          )}
          <div className="actions">
            <button className="primary" onClick={copy} disabled={!output}>{toast === "Copied!" ? "Copied!" : "Copy Output"}</button>
            <button onClick={() => download("txt")} disabled={!output}>Export .txt</button>
            <button onClick={() => download("md")} disabled={!output}>Export .md</button>
            <button onClick={() => download("rtf")} disabled={!output} title="Opens in Word, Google Docs, and LibreOffice">Export .rtf</button>
            <button onClick={() => window.print()} disabled={!output}>Print / PDF</button>
          </div>
          {mode === "grammar" && result && (() => {
            const accepted = fixes.filter((c) => c.paraphrased !== c.original).length;
            const noteText = !result.confident
              ? "Large changes were made. Please review them."
              : fixes.length === 0
                ? "No changes suggested."
                : accepted === 0
                  ? "All changes rejected — showing original text."
                  : accepted < fixes.length
                    ? `${accepted} of ${fixes.length} fixes applied.`
                    : "Corrections applied.";
            return <p className={result.confident ? "muted" : "kept note"}>{noteText}</p>;
          })()}
          {mode === "summarize" && result && (
            <p className="muted">{result.original_words} words → {result.summary_words} words,{" "}
              {Math.max(0, Math.round((1 - result.summary_words / result.original_words) * 100))}% shorter</p>
          )}
        </section>}
      </div>

      {mode === "grammar" && fixes.length > 0 && (
        <section>
          <h2>Fixes <span className="badge">{fixes.length}</span></h2>
          <button className="primary" onClick={acceptAll}>Accept All</button>
          <ol>
            {sentences.map((c, i) => c.changed && (
              <li key={i} className={c.confident ? "" : "kept"}>
                <del>{c.original}</del>
                <span>{c.corrected}</span>
                <div className="actions">
                  <button aria-pressed={c.paraphrased !== c.original} onClick={() => setSentence(i, { ...c, paraphrased: c.corrected })}>Accept</button>
                  <button aria-pressed={c.paraphrased === c.original} onClick={() => setSentence(i, { ...c, paraphrased: c.original })}>Reject</button>
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}

      {mode === "paraphrase" && sentences.length > 0 && (
        <section>
          <h2>Sentence by sentence</h2>
          <ol>
            {sentences.map((s, i) => {
              const changed = s.paraphrased !== s.original;
              const pct = changed ? wordChangePercent(s.original, s.paraphrased) : 0;
              return (
                <li key={i} className={s.confident ? "" : "kept"}>
                  <small>
                    {changed ? "Changed" : "Kept original"}
                    {changed && <span className="change-pill">{pct}% changed</span>}
                  </small>
                  {changed && <del>{s.original}</del>}
                  {s.alternatives?.length > 1
                    ? <button className="sentence" title="Show the next alternative" onClick={() => cycle(i)}>{s.paraphrased}</button>
                    : <span>{s.paraphrased}</span>}
                  <div className="actions">
                    {s.alternatives?.length > 1 && <button onClick={() => cycle(i)}>Next alternative</button>}
                    <button onClick={() => rephrase(i)} disabled={busy !== null}>{busy === i ? "Working…" : "Re-phrase sentence"}</button>
                  </div>
                  {!s.confident && <small>No rewrite passed the meaning and wording checks — try adding punctuation, another mode, or switching engines.</small>}
                </li>
              );
            })}
          </ol>
        </section>
      )}
      <History items={history}
        onRestore={(item) => { remember(); restore(item); }}
        onDelete={(id) => setHistory((h) => h.filter((item) => item.id !== id))}
        onClearAll={() => setHistory([])} />
      {toast && <div className="toast" role="status">{toast}</div>}
    </main>
  );
}
