import { useCallback, useEffect, useState } from "react";
import { RefreshIcon } from "./components/Icons.jsx";
import {
  getBrowserModelState,
  preloadBrowserModel,
  subscribeBrowserModel,
} from "./engine/browserClient.js";
import { MODEL_PRESETS } from "./engine/nlp.js";

export default function Status({ api, browserMode = false }) {
  const [status, setStatus] = useState(browserMode ? "Load" : "Checking…");
  const [tone, setTone] = useState("warn");
  const [browserState, setBrowserState] = useState(getBrowserModelState);

  const check = useCallback(() => {
    if (browserMode) return;
    fetch(`${api}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => {
        const t5Ready = Boolean(d.engines?.available_engines?.t5?.ready || d.paraphraser_weights_found);
        const ver = d.paraphraser_version
          ? `v${d.paraphraser_version}`
          : d.paraphraser_mode_prefixes
            ? "v7"
            : "v6";
        if (t5Ready) {
          setStatus(`Ready · ${ver}`);
          setTone("ready");
        } else {
          setStatus("Model offline");
          setTone("warn");
        }
      })
      .catch(() => {
        setStatus("Offline");
        setTone("offline");
      });
  }, [api, browserMode]);

  useEffect(() => {
    if (browserMode) return subscribeBrowserModel(setBrowserState);
    check();
    return undefined;
  }, [browserMode, check]);

  if (browserMode) {
    const { phase, progress, file, error, preset, cached } = browserState;
    const meta = MODEL_PRESETS[preset] || MODEL_PRESETS.v7;
    const pillTone =
      phase === "ready" || (phase === "idle" && cached)
        ? "ready"
        : phase === "error"
          ? "offline"
          : "warn";
    const label =
      phase === "ready"
        ? `Ready · ${meta.id}`
        : phase === "loading"
          ? cached
            ? `Loading ${meta.id}…`
            : `Loading ${meta.id} · ${progress}%`
          : phase === "error"
            ? `Retry ${meta.id}`
            : cached
              ? `Cached · ${meta.id}`
              : `Load ${meta.id}`;
    const title =
      phase === "ready"
        ? `OpenQuil ${meta.label} is loaded in this browser (100% private)`
        : phase === "loading"
          ? cached
            ? `Warming OpenQuil ${meta.label} from browser cache`
            : `Downloading ${file || meta.label} (${progress}%) — cached after first load`
          : phase === "error"
            ? error || "Failed to load model. Click to retry."
            : cached
              ? `OpenQuil ${meta.label} is already cached in this browser — click to warm it up`
              : `Click to load OpenQuil ${meta.label} (${meta.approxSize}, cached once)`;

    return (
      <button
        className={`status-pill is-${pillTone}${phase === "loading" ? " is-loading-pill" : ""}`}
        onClick={() => {
          if (phase !== "loading" && phase !== "ready") preloadBrowserModel().catch(() => {});
        }}
        title={title}
      >
        <span className="status-dot" aria-hidden="true" />
        <span>{label}</span>
        {phase !== "ready" && phase !== "loading" && (
          <RefreshIcon width={13} height={13} className="status-refresh" />
        )}
      </button>
    );
  }

  return (
    <button
      className={`status-pill is-${tone}`}
      onClick={() => {
        setTone("warn");
        check();
      }}
      title="Check OpenQuil backend status"
    >
      <span className="status-dot" aria-hidden="true" />
      <span>{status}</span>
      <RefreshIcon width={13} height={13} className="status-refresh" />
    </button>
  );
}
