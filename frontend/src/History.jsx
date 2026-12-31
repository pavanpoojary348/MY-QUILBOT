const ENGINE_NAMES = {
  t5: "Local T5",
  ollama: "Ollama",
  openai_compat: "Cloud API",
};

export default function History({ items, onRestore, onDelete, onClearAll }) {
  return (
    <details className="history">
      <summary>History ({items.length})</summary>
      <div className="history-header">
        <p className="muted">The last 20 runs, saved only in this browser.</p>
        {items.length > 0 && onClearAll && <button onClick={onClearAll}>Clear all</button>}
      </div>
      <ul>
        {items.map((item) => (
          <li key={item.id}>
            <small>
              {item.mode}
              {item.engine ? ` · ${ENGINE_NAMES[item.engine] || item.engine}` : ""}
              {` · ${new Date(item.id).toLocaleString()}`}
            </small>
            <span>{item.input.slice(0, 80)}</span>
            <div className="actions">
              <button onClick={() => onRestore(item)}>Restore</button>
              <button onClick={() => onDelete(item.id)}>Delete</button>
            </div>
          </li>
        ))}
      </ul>
    </details>
  );
}
