import { useEffect, useRef, useState } from "react";

const API = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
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
  return data;
}

const words = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);
// Splits a token into leading punctuation, the word, and trailing punctuation.
const parts = (token) => token.match(/^([^\p{L}\p{N}]*)(.*?)([^\p{L}\p{N}]*)$/u).slice(1);

export default function App() {
  const [mode, setMode] = useState("paraphrase");
  const [input, setInput] = useState("");
  const [result, setResult] = useState(null);
  const [output, setOutput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [picker, setPicker] = useState(null);
  const run = useRef(0); // ignores responses that arrive after the text or mode changed
  const lookup = useRef(0);

  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(""), 2000);
    return () => clearTimeout(id);
  }, [toast]);

  useEffect(() => {
    if (!picker) return;
    const onKey = (e) => {
      if (e.key === "Escape") {
        lookup.current++;
        setPicker(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [picker]);

  function reset(nextInput) {
    run.current++;
    lookup.current++;
    setInput(nextInput);
    setResult(null);
    setOutput("");
    setError("");
    setPicker(null);
    setLoading(false);
  }

  async function submit() {
    const text = input.trim();
    reset(input);
    const id = run.current;
    setLoading(true);
    const single = text.length <= 1000 && !/\n|[.!?]\s+\S/.test(text);
    const path = mode === "grammar" ? "/grammar" : single ? "/paraphrase" : "/paraphrase-paragraph";
    try {
      const data = await post(path, { text });
      if (id !== run.current) return;
      setResult(data);
      setOutput(data.corrected ?? data.paraphrased);
    } catch (err) {
      if (id === run.current) setError(err.message);
    } finally {
      if (id === run.current) setLoading(false);
    }
  }

  const tokens = output.split(/(\s+)/);

  async function openSynonyms(index) {
    if (picker?.index === index) {
      lookup.current++;
      setPicker(null);
      return;
    }
    const word = parts(tokens[index])[1];
    if (!word) return;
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
      const data = await post("/synonyms", { text: tokens.slice(start, end + 1).join(""), word });
      if (id === lookup.current) setPicker({ index, word, options: data.synonyms });
    } catch (err) {
      if (id === lookup.current) setPicker({ index, word, options: [], error: err.message });
    }
  }

  function replace(synonym) {
    const [lead, word, tail] = parts(tokens[picker.index]);
    const cased = word[0] === word[0].toUpperCase() ? synonym[0].toUpperCase() + synonym.slice(1) : synonym;
    const next = [...tokens];
    next[picker.index] = lead + cased + tail;
    setOutput(next.join(""));
    setPicker(null);
  }

  async function paste() {
    try {
      reset((await navigator.clipboard.readText()).slice(0, LIMIT));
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

  const sentences = result?.sentences ?? (result && mode === "paraphrase" ? [result] : []);

  return (
    <main>
      <h1>AI Writing Assistant</h1>
      <nav role="tablist">
        {[["paraphrase", "Paraphraser"], ["grammar", "Grammar Checker"]].map(([key, label]) => (
          <button key={key} role="tab" aria-selected={mode === key} onClick={() => { setMode(key); reset(input); }}>
            {label}
          </button>
        ))}
      </nav>

      {error && <p className="banner" role="alert">{error}</p>}

      <div className="panes">
        <section>
          <textarea value={input} maxLength={LIMIT} aria-label="Input text"
            placeholder="Type or paste your text…" onChange={(e) => reset(e.target.value)} />
          <p className="count">{words(input)} words · {input.length}/{LIMIT} characters</p>
          <div className="actions">
            <button onClick={() => reset("")} disabled={!input}>Clear</button>
            <button onClick={paste}>Paste</button>
            <button onClick={() => reset(SAMPLES[mode])}>Sample Text</button>
            <button className="primary" onClick={submit} disabled={loading || !input.trim()}>
              {loading ? "Working…" : mode === "grammar" ? "Check grammar" : "Paraphrase"}
            </button>
          </div>
        </section>

        <section aria-live="polite">
          <div className="output">
            {loading ? (
              <div aria-label="Loading">{[90, 100, 70].map((w) => <div key={w} className="skeleton" style={{ width: `${w}%` }} />)}</div>
            ) : !output ? (
              <span className="muted">Your result appears here.</span>
            ) : (
              tokens.map((t, i) => (/^\s*$/.test(t) ? t : (
                <button
                  key={i}
                  className={picker?.index === i ? "word is-selected" : "word"}
                  onClick={() => openSynonyms(i)}
                >{t}</button>
              )))
            )}
          </div>
          <p className="count">{words(output)} words · {output.length} characters{output && " · tap a word for synonyms"}</p>
          {picker && (
            <div className="picker">
              <strong>{picker.word}</strong>
              {picker.options === null ? <span>Finding synonyms…</span>
                : picker.error ? <span>{picker.error}</span>
                : picker.options.length === 0 ? <span>No synonyms found.</span>
                : picker.options.map((s) => <button key={s} onClick={() => replace(s)}>{s}</button>)}
              <button onClick={() => { lookup.current++; setPicker(null); }} aria-label="Close">✕</button>
            </div>
          )}
          <div className="actions">
            <button className="primary" onClick={copy} disabled={!output}>{toast === "Copied!" ? "Copied!" : "Copy Output"}</button>
          </div>
          {mode === "grammar" && result && (
            <p className={result.confident ? "muted" : "kept note"}>
              {!result.confident ? "Large changes were made. Please review them."
                : result.corrected === result.original ? "No changes suggested." : "Corrections applied."}
            </p>
          )}
        </section>
      </div>

      {sentences.length > 0 && (
        <section>
          <h2>Sentence by sentence</h2>
          <ol>
            {sentences.map((s, i) => {
              const changed = s.paraphrased !== s.original;
              return (
                <li key={i} className={s.confident ? "" : "kept"}>
                  <small>{changed ? "Changed" : "Kept original"}</small>
                  {changed && <del>{s.original}</del>}
                  <span>{s.paraphrased}</span>
                  {!s.confident && <small>No rewrite passed the meaning and wording checks.</small>}
                </li>
              );
            })}
          </ol>
        </section>
      )}
      {toast && <div className="toast" role="status">{toast}</div>}
    </main>
  );
}
