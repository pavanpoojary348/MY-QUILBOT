import { HistoryIcon, TrashIcon } from "./components/Icons.jsx";

export default function History({ items, onRestore, onDelete, onClearAll, onClose }) {
  return (
    <div className="history-backdrop" onClick={onClose}>
      <aside
        className="history-drawer card-surface"
        role="dialog"
        aria-modal="true"
        aria-label="Recent History"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="history-drawer-head">
          <span className="summary-title">
            <HistoryIcon width={16} height={16} />
            Recent History
            <span className="count-pill">{items.length}</span>
          </span>
          <button className="icon-btn" onClick={onClose} aria-label="Close history">✕</button>
        </div>
        <div className="history-body">
          <div className="history-header">
            <p className="muted">Last 20 runs, saved privately in this browser only.</p>
            {items.length > 0 && onClearAll && (
              <button className="btn-ghost danger" onClick={onClearAll}>
                <TrashIcon width={14} height={14} /> Clear all
              </button>
            )}
          </div>
          {items.length === 0 ? (
            <p className="muted">Your completed runs will appear here.</p>
          ) : (
            <ul>
              {items.map((item) => (
                <li key={item.id} className="history-item">
                  <div className="history-meta">
                    <span className="mode-badge">{item.mode}</span>
                    <small>{new Date(item.id).toLocaleString()}</small>
                  </div>
                  <span className="history-preview">
                    {item.input.slice(0, 110)}{item.input.length > 110 ? "…" : ""}
                  </span>
                  <div className="actions">
                    <button className="btn-soft" onClick={() => onRestore(item)}>Restore</button>
                    <button className="btn-ghost danger" onClick={() => onDelete(item.id)}>Delete</button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>
    </div>
  );
}
