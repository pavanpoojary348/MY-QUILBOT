import { useCallback, useEffect, useState } from "react";
import { RefreshIcon } from "./components/Icons.jsx";
import {
  getBrowserModelState,
  preloadBrowserModel,
  subscribeBrowserModel,
} from "./engine/browserClient.js";

export default function Status({ api, browserMode = false }) {
  const [status, setStatus] = useState(browserMode ? "Load v8" : "Checking…");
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
    const { phase, progress, file, error } = browserState;
    const pillTone =
      phase === "ready" ? "ready" : phase === "error" ? "offline" : "warn";
    const label =
      phase === "ready"
        ? "Ready · v8"
        : phase === "loading"
          ? `Loading v8 · ${progress}%`
          : phase === "error"
            ? "Retry v8"
            : "Load v8";
    const title =
      phase === "ready"
        ? "OpenQuil v8 is loaded in this browser (100% private)"
        : phase === "loading"
          ? `Downloading ${file || "OpenQuil v8"} (${progress}%) — cached after first load`
          : phase === "error"
            ? error || "Failed to load model. Click to retry."
            : "Click to preload OpenQuil v8 in your browser (downloads once, then cached)";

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
