import { useCallback, useEffect, useState } from "react";

const SHORT_NAMES = {
  t5: "Local T5",
  ollama: "Ollama",
  openai_compat: "Cloud API",
};

export default function Status({ api, onEngines }) {
  const [status, setStatus] = useState("Checking…");
  const check = useCallback(() => {
    fetch(`${api}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => {
        if (onEngines && d.engines) onEngines(d.engines);
        const avail = d.engines?.available_engines || {};
        const anyReady = Object.values(avail).some((e) => e.ready);
        if (anyReady) {
          const active = d.engines?.active_engine;
          const t5Tag = active === "t5" ? (d.paraphraser_mode_prefixes ? "Local T5 v7" : "Local T5 v6") : null;
          setStatus(`Ready · ${t5Tag || SHORT_NAMES[active] || active || "OK"}`);
        } else if (d.paraphraser_weights_found) {
          setStatus(d.paraphraser_mode_prefixes ? "Ready · Local T5 v7" : "Ready · Local T5 v6");
        } else {
          setStatus("Setup engine");
        }
      })
      .catch(() => {
        if (onEngines) onEngines(null);
        setStatus("Offline");
      });
  }, [api, onEngines]);
  useEffect(check, [check]);
  return <button className="status" onClick={check} title="Check backend status again">{status} ↻</button>;
}
