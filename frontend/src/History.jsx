export default function History({ items, onRestore, onDelete }) {
  return (
    <details className="history">
      <summary>History ({items.length})</summary>
      <p className="muted">The last 20 runs, saved only in this browser.</p>
      <ul>
        {items.map((item) => (
          <li key={item.id}>
            <small>{item.mode} · {new Date(item.id).toLocaleString()}</small>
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
