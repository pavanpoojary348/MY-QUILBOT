import { useEffect, useMemo, useRef, useState } from "react";
import Stats from "./Stats.jsx";
import History from "./History.jsx";
import Status from "./Status.jsx";
import {
  AlignIcon,
  CheckCircleIcon,
  CheckIcon,
  ClipboardIcon,
  CopyIcon,
  DownloadIcon,
  GaugeIcon,
  LockIcon,
  LogoMark,
  MoonIcon,
  PrinterIcon,
  RedoIcon,
  RefreshIcon,
  SparkleIcon,
  SunIcon,
  TrashIcon,
  UndoIcon,
  UploadIcon,
} from "./components/Icons.jsx";
import { markChanges } from "./utils/diff.js";
import { buildRtf, fleschScore, wordChangePercent } from "./utils/text.js";
import {
  browserPost,
  getBrowserModelState,
  setBrowserModelPreset,
  subscribeBrowserModel,
  triggerBackgroundPreload,
} from "./engine/browserClient.js";
import { MODEL_PRESETS } from "./engine/nlp.js";

const RAW_API = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/$/, "");
const FORCE_MODE = (import.meta.env.VITE_ENGINE_MODE || "").trim().toLowerCase();
const USE_BROWSER =
  FORCE_MODE === "browser" || (!RAW_API && !import.meta.env.DEV && FORCE_MODE !== "backend");
const API = RAW_API || (import.meta.env.PROD ? "/api" : "http://127.0.0.1:8000");
const LIMIT = 5000;
const SAMPLES = {
  paraphrase: "The team finished the project ahead of schedule. Everyone was happy with the final results.",
  grammar: "she go to school every days. He dont likes the new teacher.",
  summarize: "Artificial intelligence is transforming education by helping students learn at their own pace. Adaptive platforms analyze where a learner struggles and offer targeted practice immediately. Teachers also save hours on routine grading, allowing them to spend more time mentoring students one-on-one. However, responsible adoption requires clear academic integrity guidelines, equitable access to devices, and careful attention to student privacy.",
  stats: "In today's fast-paced world, it is important to note that in order to make a decision, teams must take into consideration a large number of factors. Furthermore, the proposal was reviewed by the leadership team. Additionally, the plan was approved by the board due to the fact that it saves money.",
};
const STARTERS = {
  paraphrase: [
    ["Project update", "The team finished the project ahead of schedule. Everyone was happy with the final results."],
    ["Wikipedia bio", "Born in Ranchi, Dhoni made his first-class debut for Bihar in 1999. He made his debut for the Indian cricket team in 2004."],
    ["Academic line", "Despite the heavy rain, the team decided to continue the match because the tournament schedule could not be delayed."],
  ],
  grammar: [
    ["Subject–verb fix", "she go to school every days. He dont likes the new teacher."],
    ["Past tense fix", "Yesterday I buyed a new laptop and it work very good."],
    ["Capitalization", "my friend ravi live in mumbai and love cricket."],
  ],
  summarize: [
    ["AI in education", SAMPLES.summarize],
    ["Remote work note", "Remote work offers flexibility and cuts down daily commute times for employees. Companies can hire talented people from anywhere without requiring relocation. However, distributed teams must communicate clearly to avoid isolation and misunderstandings. Regular check-ins, written documentation, and shared goals keep everyone aligned."],
  ],
};

async function post(path, body) {
  if (USE_BROWSER) return browserPost(path, body);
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

const MODES = ["standard", "fluency", "formal", "academic", "simple", "creative", "expand", "shorten"];
const ENGINE = "t5";
const TABS = [
  ["paraphrase", "Paraphraser", SparkleIcon],
  ["grammar", "Grammar", CheckCircleIcon],
  ["summarize", "Summarizer", AlignIcon],
  ["stats", "Readability", GaugeIcon],
];
const PREFS_KEY = "openquil-prefs";
const THEME_KEY = "openquil-theme-v2";

function loadPrefs() {
  try {
    const raw = JSON.parse(localStorage.getItem(PREFS_KEY));
    if (!raw || typeof raw !== "object") return {};
    return {
      style: MODES.includes(raw.style) ? raw.style : undefined,
      level: [1, 2, 3].includes(raw.level) ? raw.level : undefined,
    };
  } catch {
    return {};
  }
}

function loadTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // ignore storage errors
  }
  return "light";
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

const words = (t) => {
  const cleaned = (t || "").replace(/^•\s*/gm, "").trim();
  return cleaned ? cleaned.split(/\s+/).filter(Boolean).length : 0;
};
const parts = (token) => token.match(/^([^\p{L}\p{N}]*)(.*?)([^\p{L}\p{N}]*)$/u).slice(1);

const HISTORY_KEY = "quillbot-history";
const VALID_TOOLS = new Set(TABS.map(([key]) => key));
function loadHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_KEY));
    if (!Array.isArray(saved)) return [];
    return saved
      .filter(
        (item) =>
          item &&
          typeof item === "object" &&
          typeof item.id === "number" &&
          VALID_TOOLS.has(item.mode) &&
          typeof item.input === "string" &&
          typeof item.output === "string" &&
          item.result &&
          typeof item.result === "object",
      )
      .slice(0, 20);
  } catch {
    return [];
  }
}

export default function App() {
  const [theme, setTheme] = useState(loadTheme);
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
  const [semanticCheck, setSemanticCheck] = useState(false);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(null);
  const [length, setLength] = useState(2);
  const [format, setFormat] = useState("paragraph");
  const limit = mode === "summarize" || mode === "stats" ? 20000 : LIMIT;
  const [compare, setCompare] = useState(false);
  const [editingOutput, setEditingOutput] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState(loadHistory);
  const [stack, setStack] = useState({ past: [], future: [] });
  const [modelState, setModelState] = useState(getBrowserModelState);
  const typedAt = useRef(0);
  const run = useRef(0);
  const lookup = useRef(0);
  const pickerRef = useRef(null);

  useEffect(() => {
    if (!USE_BROWSER) return undefined;
    return subscribeBrowserModel(setModelState);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  useEffect(() => {
    if (!showHistory) return;
    const onKey = (e) => {
      if (e.key === "Escape") setShowHistory(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showHistory]);

  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(""), 2000);
    return () => clearTimeout(id);
  }, [toast]);

  useEffect(() => {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({ style, level }));
    } catch {
      // Storage unavailable
    }
  }, [style, level]);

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
    setLoading(false);
    setBusy(null);
    setEditingOutput(false);
  }

  const frozen = freeze;
  const options = {
    mode: style,
    synonyms_level: level,
    freeze_words: frozen,
    engine: ENGINE,
    polish_grammar: polishGrammar,
    ...(USE_BROWSER ? { semantic_check: semanticCheck } : {}),
  };
  const sentences = !result || mode === "summarize" ? []
    : result.sentences ?? (mode === "grammar" ? result.changes.map((c) => ({ ...c, paraphrased: c.corrected })) : [result]);
  const fixes = mode === "grammar" ? sentences.filter((c) => c.changed) : [];

  function acceptAll() {
    edit();
    let text = "";
    const next = sentences.map((c, i) => {
      text += (i ? "\n".repeat(Math.max(0, c.line - sentences[i - 1].line)) || " " : "") + c.corrected;
      return { ...c, paraphrased: c.corrected };
    });
    setOutput(text);
    setResult({ ...result, sentences: next });
    lookup.current++;
    setPicker(null);
  }

  function setSentence(i, sentence) {
    const range = spans(output, sentences)[i];
    if (!range || range[0] === -1) {
      setToast("Output was edited manually — run again to update sentence options.");
      return;
    }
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
      const data = await post("/paraphrase", {
        text: sentences[i].original,
        ...options,
        ...(USE_BROWSER ? { forceSample: true, avoid: sentences[i].paraphrased } : {}),
      });
      if (id !== run.current) return;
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
      // Storage full or blocked
    }
  }, [history]);

  const snapshot = () => ({ mode, input, result, output });
  function remember() {
    setStack((s) => ({ past: [...s.past, snapshot()].slice(-50), future: [] }));
  }
  function restore(state) {
    reset(state.input);
    setMode(state.mode);
    setResult(state.result);
    setOutput(state.output);
  }
  function change(nextInput) {
    typedAt.current = 0;
    if (USE_BROWSER && nextInput.trim() && (mode === "paraphrase" || mode === "grammar")) {
      triggerBackgroundPreload();
    }
    remember();
    reset(nextInput);
  }
  function type(nextInput, at) {
    if (USE_BROWSER && nextInput.trim() && (mode === "paraphrase" || mode === "grammar")) {
      triggerBackgroundPreload();
    }
    if (at - typedAt.current > 1000) remember();
    typedAt.current = at;
    reset(nextInput);
  }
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
      const extra = mode === "summarize" ? { length: ["short", "medium", "long"][length - 1], format, engine: ENGINE }
        : mode === "grammar" ? { engine: ENGINE } : options;
      const data = await post(path, { text, ...extra });
      if (id !== run.current) return;
      const next = data.summary ?? data.corrected ?? data.paraphrased;
      setResult(data);
      setOutput(next);
      setHistory((h) => [{ id: Date.now(), mode, input, result: data, output: next }, ...h].slice(0, 20));
    } catch (err) {
      if (id === run.current) setError(err.message);
    } finally {
      if (id === run.current) setLoading(false);
    }
  }

  const tokens = output.split(/(\s+)/);
  const marks = useMemo(
    () => (compare && result && (mode === "paraphrase" || mode === "grammar") ? markChanges(result.original, output) : null),
    [compare, result, mode, output],
  );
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
    let start = index;
    while (start > 0) {
      const prev = tokens[start - 1];
      if (/[.!?]$/.test(prev) || prev.includes("\n") || parts(prev)[1].toLowerCase() === word.toLowerCase()) break;
      start--;
    }
    let end = index;
    while (end < tokens.length - 1 && !/[.!?]$/.test(tokens[end]) && !tokens[end + 1].includes("\n")) end++;
    const id = ++lookup.current;
    setPicker({ index, word, options: null });
    try {
      const data = await post("/synonyms", {
        text: tokens.slice(start, end + 1).join(""),
        word,
        engine: ENGINE,
        ...(USE_BROWSER ? { semantic_check: semanticCheck } : {}),
      });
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
    link.download = `openquil.${extension}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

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

  const primaryLabel = loading
    ? "Working…"
    : mode === "grammar"
      ? "Check Grammar"
      : mode === "summarize"
        ? "Summarize"
        : "Paraphrase";

  return (
    <div className="app-shell">
      <div className="bg-aura" aria-hidden="true" />
      <main>
        <header className="topbar">
          <div className="brand">
            <span className="brand-mark"><LogoMark /></span>
            <div className="brand-row">
              <h1>Open<span className="brand-accent">Quil</span></h1>
              <span className="brand-tag">Open</span>
            </div>
          </div>

          <nav className="tool-tabs" role="tablist" aria-label="Writing tools">
            {TABS.map(([key, label, Icon]) => (
              <button
                key={key}
                role="tab"
                aria-selected={mode === key}
                onClick={() => {
                  if (mode === key) return;
                  remember();
                  setMode(key);
                  reset(input);
                }}
              >
                <Icon width={15} height={15} />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="header-controls">
            <button
              className="btn-ghost history-toggle"
              onClick={() => setShowHistory((v) => !v)}
              aria-expanded={showHistory}
              title="Open recent history"
            >
              History <span className="count-pill">{history.length}</span>
            </button>
            {USE_BROWSER && (
              <div className="seg-toggle model-switch" role="group" aria-label="OpenQuil model size">
                {["v7", "v9"].map((key) => (
                  <button
                    key={key}
                    aria-pressed={modelState.preset === key}
                    title={MODEL_PRESETS[key].description}
                    onClick={() => setBrowserModelPreset(key)}
                  >
                    {MODEL_PRESETS[key].shortLabel}
                  </button>
                ))}
              </div>
            )}
            <Status api={API} browserMode={USE_BROWSER} />
            <button
              className="icon-btn theme-btn"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            >
              {theme === "dark" ? <SunIcon width={16} height={16} /> : <MoonIcon width={16} height={16} />}
            </button>
          </div>
        </header>

        {error && <p className="banner" role="alert">{error}</p>}

        <div className="studio-card card-surface">
          {mode === "paraphrase" && (
            <div className="studio-toolbar">
              <div className="mode-strip" role="group" aria-label="Paraphrase mode">
                {MODES.map((m) => (
                  <button key={m} className="mode-pill" aria-pressed={style === m} onClick={() => setStyle(m)}>
                    {m}
                  </button>
                ))}
              </div>

              <div className="toolbar-controls">
                <label className="slider-control">
                  <span>Synonyms</span>
                  <strong className="accent-text">{["Low", "Medium", "High"][level - 1]}</strong>
                  <input type="range" min="1" max="3" value={level} onChange={(e) => setLevel(Number(e.target.value))} />
                </label>

                <label className="switch-control">
                  <input type="checkbox" checked={polishGrammar} onChange={(e) => setPolishGrammar(e.target.checked)} />
                  <span className="switch-track" aria-hidden="true"><span className="switch-thumb" /></span>
                  <span>Polish grammar</span>
                </label>

                {USE_BROWSER && (
                  <label className="switch-control" title="Optional ~22 MB MiniLM meaning-similarity reranker (downloaded once)">
                    <input type="checkbox" checked={semanticCheck} onChange={(e) => setSemanticCheck(e.target.checked)} />
                    <span className="switch-track" aria-hidden="true"><span className="switch-thumb" /></span>
                    <span>Meaning check</span>
                  </label>
                )}

                <div className="freeze-box">
                  <LockIcon width={14} height={14} className="freeze-icon" />
                  <input
                    type="text"
                    value={draft}
                    maxLength={64}
                    onChange={(e) => setDraft(e.target.value)}
                    onKeyDown={addFrozen}
                    aria-label="Freeze words"
                    placeholder="Freeze a term + Enter"
                  />
                </div>
              </div>

              {freeze.length > 0 && (
                <div className="freeze-chips">
                  {freeze.map((term) => (
                    <button key={term} className="chip-lock" aria-label={`Unfreeze ${term}`} onClick={() => setFreeze(freeze.filter((f) => f !== term))}>
                      <LockIcon width={11} height={11} />
                      <span>{term}</span>
                      <span aria-hidden="true">×</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {mode === "summarize" && (
            <div className="studio-toolbar summarize-bar">
              <div className="mode-strip" role="group" aria-label="Summary format">
                {["paragraph", "bullets"].map((f) => (
                  <button key={f} className="mode-pill" aria-pressed={format === f} onClick={() => setFormat(f)}>
                    {f}
                  </button>
                ))}
              </div>
              <label className="slider-control">
                <span>Length</span>
                <strong className="accent-text">{["Short", "Medium", "Long"][length - 1]}</strong>
                <input type="range" min="1" max="3" value={length} onChange={(e) => setLength(Number(e.target.value))} />
              </label>
            </div>
          )}

          <div className="panes">
            <section className="pane pane-input">
              <div className="pane-header">
                <span className="pane-title">Source text</span>
                <span className="pane-meta">
                  <b>{words(input)}</b> words · {input.length}/{limit}
                </span>
              </div>

              <textarea
                value={input}
                maxLength={limit}
                aria-label="Input text"
                placeholder="Type or paste your text here… (Press Ctrl+Enter to run)"
                onChange={(e) => type(e.target.value, e.timeStamp)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && mode !== "stats" && !loading && input.trim()) submit();
                }}
              />

              <div className="pane-footer">
                <div className="tool-actions">
                  <button className="btn-ghost" onClick={() => change("")} disabled={!input} title="Clear input">
                    <TrashIcon width={15} height={15} /> Clear
                  </button>
                  <button className="icon-btn" onClick={undo} disabled={!stack.past.length} aria-label="Undo" title="Undo">
                    <UndoIcon width={15} height={15} />
                  </button>
                  <button className="icon-btn" onClick={redo} disabled={!stack.future.length} aria-label="Redo" title="Redo">
                    <RedoIcon width={15} height={15} />
                  </button>
                  <button className="btn-ghost" onClick={paste} title="Paste from clipboard">
                    <ClipboardIcon width={15} height={15} /> Paste
                  </button>
                  <label className="btn-ghost upload-btn" title="Upload .txt or .md file">
                    <UploadIcon width={15} height={15} /> Upload
                    <input type="file" accept=".txt,.md" onChange={upload} />
                  </label>
                  <button className="btn-ghost" onClick={() => change(SAMPLES[mode] ?? SAMPLES.paraphrase)}>
                    Sample
                  </button>
                </div>

                {mode !== "stats" && (
                  <button
                    className={`btn-primary${loading ? " is-loading" : ""}`}
                    onClick={submit}
                    disabled={loading || !input.trim()}
                  >
                    <SparkleIcon width={16} height={16} />
                    <span>{primaryLabel}</span>
                  </button>
                )}
              </div>
            </section>

            {mode === "stats" ? (
              <div className="pane pane-stats">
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
              </div>
            ) : (
              <section className="pane pane-output" aria-live="polite">
                <div className="pane-header">
                  <div className="pane-title-group">
                    <span className="pane-title">Output</span>
                  </div>
                  <div className="output-header-controls">
                    {output && !loading && (
                      <button
                        className="btn-ghost edit-toggle"
                        aria-pressed={editingOutput}
                        onClick={() => {
                          if (!editingOutput) {
                            edit();
                            lookup.current++;
                            setPicker(null);
                          }
                          setEditingOutput((v) => !v);
                        }}
                        title={editingOutput ? "Finish editing output" : "Edit output text directly"}
                      >
                        {editingOutput ? "Done" : "Edit"}
                      </button>
                    )}
                    {result && !editingOutput && (mode === "paraphrase" || mode === "grammar") && (
                      <div className="seg-toggle" role="group" aria-label="Diff view">
                        <button aria-pressed={!compare} onClick={() => setCompare(false)}>Clean</button>
                        <button aria-pressed={compare} onClick={() => setCompare(true)}>Compare</button>
                      </div>
                    )}
                  </div>
                </div>

                <div className="output">
                  {loading ? (
                    <div className="loading-state" aria-label="Loading">
                      <div className="loading-badge">
                        <SparkleIcon width={14} height={14} />{" "}
                        {USE_BROWSER && modelState.phase === "loading"
                          ? `Downloading OpenQuil ${MODEL_PRESETS[modelState.preset]?.label || "model"} (${modelState.progress}%)…`
                          : USE_BROWSER && modelState.file
                            ? `Rewriting (${modelState.file})…`
                            : "Crafting your rewrite…"}
                      </div>
                      {USE_BROWSER && modelState.phase === "loading" && (
                        <>
                          <div className="model-progress-track" aria-hidden="true">
                            <div
                              className="model-progress-fill"
                              style={{ width: `${Math.max(4, modelState.progress)}%` }}
                            />
                          </div>
                          <small className="muted">
                            First-time download only ({modelState.file || "model weights"}). Saved in your browser cache for future visits.
                          </small>
                        </>
                      )}
                      {[92, 100, 76, 54].map((w, i) => (
                        <div key={w} className="skeleton" style={{ width: `${w}%`, animationDelay: `${i * 0.1}s` }} />
                      ))}
                    </div>
                  ) : !output ? (
                    <div className="empty-state">
                      <div className="empty-icon"><SparkleIcon width={22} height={22} /></div>
                      <strong>Ready when you are</strong>
                      <p>Write on the left or try a quick starter below:</p>
                      <div className="starter-chips">
                        {(STARTERS[mode] ?? STARTERS.paraphrase).map(([label, sample]) => (
                          <button key={label} className="starter-chip" onClick={() => change(sample)}>
                            {label} →
                          </button>
                        ))}
                      </div>
                      {USE_BROWSER && modelState.phase !== "ready" && (
                        <small className="browser-note">
                          {modelState.cached
                            ? `OpenQuil ${MODEL_PRESETS[modelState.preset]?.label || MODEL_PRESETS.v7.label} is already cached in this browser — loads in seconds with no download.`
                            : `Runs 100% privately in your browser via OpenQuil ${MODEL_PRESETS[modelState.preset]?.label || MODEL_PRESETS.v7.label} (${MODEL_PRESETS[modelState.preset]?.approxSize || MODEL_PRESETS.v7.approxSize} once, then cached).`}
                        </small>
                      )}
                    </div>
                  ) : editingOutput ? (
                    <textarea
                      className="output output-editor"
                      value={output}
                      aria-label="Editable output text"
                      onChange={(e) => setOutput(e.target.value)}
                    />
                  ) : (
                    <div className="output-text">
                      {tokens.map((t, i) => {
                        if (/^\s*$/.test(t)) return t;
                        const k = wordIndex++;
                        const isWord = Boolean(parts(t)[1]);
                        return (
                          <span key={i}>
                            {marks?.removed[k] && <><del>{marks.removed[k]}</del> </>}
                            {isWord ? (
                              <button
                                className={`word${picker?.index === i ? " is-selected" : ""}${marks?.added.has(k) ? " added" : ""}`}
                                onClick={() => openSynonyms(i)}
                              >{t}</button>
                            ) : (
                              <span>{t}</span>
                            )}
                          </span>
                        );
                      })}
                      {marks?.removed[marks.total] && <> <del>{marks.removed[marks.total]}</del></>}
                    </div>
                  )}
                </div>

                {picker && (
                  <div className="picker" ref={pickerRef}>
                    <div className="picker-head">
                      <div>
                        <small className="eyebrow">Synonyms for</small>
                        <strong>{picker.word}</strong>
                      </div>
                      <button className="icon-btn" onClick={() => { lookup.current++; setPicker(null); }} aria-label="Close">✕</button>
                    </div>
                    <div className="picker-options">
                      {picker.options === null ? <span className="muted">Finding contextual matches…</span>
                        : picker.error ? <span className="muted">{picker.error}</span>
                        : picker.options.length === 0 ? <span className="muted">No contextual synonyms found.</span>
                        : picker.options.map((s) => (
                          <button key={s} className="syn-chip" onClick={() => replace(s)}>{s}</button>
                        ))}
                    </div>
                    {active >= 0 && (
                      <div className="alternatives">
                        <small className="eyebrow">Sentence alternatives</small>
                        {sentences[active].alternatives?.map((alt) => (
                          <button key={alt} aria-pressed={alt === sentences[active].paraphrased}
                            onClick={() => setSentence(active, { ...sentences[active], paraphrased: alt })}>{alt}</button>
                        ))}
                        <button className="btn-soft" onClick={() => rephrase(active)} disabled={busy !== null}>
                          <RefreshIcon width={14} height={14} /> Re-phrase sentence
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {result && !loading && (mode === "paraphrase" || mode === "grammar") && (() => {
                  const beforeWords = words(result.original);
                  const afterWords = words(output);
                  const wordDelta = afterWords - beforeWords;
                  const pctChanged = wordChangePercent(result.original, output);
                  const beforeFlesch = fleschScore(result.original);
                  const afterFlesch = fleschScore(output);
                  const fleschDelta =
                    beforeFlesch !== null && afterFlesch !== null ? afterFlesch - beforeFlesch : null;
                  return (
                    <div className="metrics-strip" aria-label="Rewrite metrics">
                      {fleschDelta !== null && (
                        <span className={`metric-chip${fleschDelta > 0 ? " is-better" : ""}`}>
                          Readability <b>{beforeFlesch} → {afterFlesch}</b>
                          {fleschDelta !== 0 && ` (${fleschDelta > 0 ? "+" : ""}${fleschDelta})`}
                        </span>
                      )}
                      <span className="metric-chip">
                        Words <b>{beforeWords} → {afterWords}</b>
                        {wordDelta !== 0 && ` (${wordDelta > 0 ? "+" : ""}${wordDelta})`}
                      </span>
                      <span className="metric-chip">
                        <b>{pctChanged}%</b> changed
                      </span>
                    </div>
                  );
                })()}

                <div className="pane-footer">
                  <span className="pane-meta">
                    <b>{words(output)}</b> words · {output.length} chars{output && " · click any word for synonyms"}
                  </span>
                  <div className="tool-actions export-dock">
                    <button className="btn-soft" onClick={() => download("txt")} disabled={!output} title="Export .txt">
                      <DownloadIcon width={14} height={14} /> .txt
                    </button>
                    <button className="btn-soft" onClick={() => download("md")} disabled={!output} title="Export .md">
                      .md
                    </button>
                    <button className="btn-soft" onClick={() => download("rtf")} disabled={!output} title="Opens cleanly in Word, Google Docs & LibreOffice">
                      .rtf
                    </button>
                    <button className="icon-btn" onClick={() => window.print()} disabled={!output} aria-label="Print or PDF" title="Print / PDF">
                      <PrinterIcon width={15} height={15} />
                    </button>
                    <button className="btn-primary compact" onClick={copy} disabled={!output}>
                      {toast === "Copied!" ? <CheckIcon width={15} height={15} /> : <CopyIcon width={15} height={15} />}
                      <span>{toast === "Copied!" ? "Copied" : "Copy"}</span>
                    </button>
                  </div>
                </div>

                {mode === "grammar" && result && (() => {
                  const accepted = fixes.filter((c) => c.paraphrased !== c.original).length;
                  const noteText = !result.confident
                    ? "Large changes were made. Please review them carefully."
                    : fixes.length === 0
                      ? "Looks clean — no grammar changes suggested."
                      : accepted === 0
                        ? "All changes rejected — showing original text."
                        : accepted < fixes.length
                          ? `${accepted} of ${fixes.length} fixes applied.`
                          : "All grammar corrections applied.";
                  return <p className={`result-note${result.confident ? "" : " is-warn"}`}>{noteText}</p>;
                })()}

                {mode === "summarize" && result && (
                  <p className="result-note">
                    {result.original_words} words → <b>{result.summary_words} words</b>
                    {" "}({result.original_words ? Math.max(0, Math.round((1 - result.summary_words / result.original_words) * 100)) : 0}% shorter · {result.mode})
                  </p>
                )}
              </section>
            )}
          </div>
        </div>

        {mode === "grammar" && fixes.length > 0 && (
          <section className="detail-section">
            <div className="subhead">
              <h2>Grammar Fixes <span className="count-pill">{fixes.length}</span></h2>
              <button className="btn-primary compact" onClick={acceptAll}>
                <CheckIcon width={14} height={14} /> Accept All
              </button>
            </div>
            <ol className="sentence-list">
              {sentences.map((c, i) => c.changed && (
                <li key={i} className={`sentence-card${c.confident ? " is-changed" : " is-kept"}`}>
                  <del>{c.original}</del>
                  <p className="sentence-new">{c.corrected}</p>
                  <div className="actions">
                    <button className="btn-soft" aria-pressed={c.paraphrased !== c.original} onClick={() => setSentence(i, { ...c, paraphrased: c.corrected })}>
                      Accept
                    </button>
                    <button className="btn-ghost" aria-pressed={c.paraphrased === c.original} onClick={() => setSentence(i, { ...c, paraphrased: c.original })}>
                      Reject
                    </button>
                  </div>
                </li>
              ))}
            </ol>
          </section>
        )}

        {mode === "paraphrase" && sentences.length > 0 && (
          <section className="detail-section">
            <div className="subhead">
              <h2>Sentence Breakdown <span className="count-pill">{sentences.length}</span></h2>
            </div>
            <ol className="sentence-list">
              {sentences.map((s, i) => {
                const changed = s.paraphrased !== s.original;
                const pct = changed ? wordChangePercent(s.original, s.paraphrased) : 0;
                return (
                  <li key={i} className={`sentence-card${s.confident ? (changed ? " is-changed" : "") : " is-kept"}`}>
                    <div className="sentence-meta">
                      <span className={`state-tag${changed ? " is-changed" : ""}`}>
                        {changed ? "Rewritten" : "Kept original"}
                      </span>
                      {changed && (
                        <span className="change-meter" title={`${pct}% distinct words changed`}>
                          <span className="meter-track"><span className="meter-fill" style={{ width: `${Math.min(100, pct)}%` }} /></span>
                          <b>{pct}% changed</b>
                        </span>
                      )}
                    </div>
                    {changed && <del>{s.original}</del>}
                    {s.alternatives?.length > 1
                      ? <button className="sentence-btn" title="Click for next alternative" onClick={() => cycle(i)}>{s.paraphrased}</button>
                      : <p className="sentence-new">{s.paraphrased}</p>}
                    <div className="actions">
                      {s.alternatives?.length > 1 && (
                        <button className="btn-soft" onClick={() => cycle(i)}>
                          Next alternative ({s.alternatives.indexOf(s.paraphrased) + 1}/{s.alternatives.length})
                        </button>
                      )}
                      {changed && (
                        <button className="btn-ghost" onClick={() => setSentence(i, { ...s, paraphrased: s.original })}>
                          Restore original
                        </button>
                      )}
                      <button className="btn-ghost" onClick={() => rephrase(i)} disabled={busy !== null}>
                        <RefreshIcon width={14} height={14} /> {busy === i ? "Working…" : "Re-phrase"}
                      </button>
                    </div>
                    {!s.confident && (
                      <small className="muted">No rewrite passed the meaning and wording checks — try adding punctuation or another mode.</small>
                    )}
                  </li>
                );
              })}
            </ol>
          </section>
        )}

        {showHistory && (
          <History
            items={history}
            onClose={() => setShowHistory(false)}
            onRestore={(item) => { remember(); restore(item); setShowHistory(false); }}
            onDelete={(id) => setHistory((h) => h.filter((item) => item.id !== id))}
            onClearAll={() => setHistory([])}
          />
        )}

        {toast && <div className="toast" role="status">{toast}</div>}
      </main>
    </div>
  );
}
