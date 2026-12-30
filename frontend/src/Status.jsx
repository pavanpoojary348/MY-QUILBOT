import { useCallback, useEffect, useState } from "react";

export default function Status({ api }) {
  const [status, setStatus] = useState("Checking…");
  const check = useCallback(() => {
    fetch(`${api}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => setStatus(d.paraphraser_weights_found ? "Ready" : "Paraphraser weights missing"))
      .catch(() => setStatus("Offline"));
  }, [api]);
  useEffect(check, [check]);
  return <button className="status" onClick={check} title="Check again">{status} ↻</button>;
}
