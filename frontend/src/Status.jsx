import { useCallback, useEffect, useState } from "react";
import { RefreshIcon } from "./components/Icons.jsx";

export default function Status({ api }) {
  const [status, setStatus] = useState("Checking…");
  const [tone, setTone] = useState("warn");

  const check = useCallback(() => {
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
  }, [api]);

  useEffect(check, [check]);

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
