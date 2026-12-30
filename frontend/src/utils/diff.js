// Word-level LCS diff: [{ type: "equal" | "insert" | "delete", text }]
export function diffWords(before, after) {
  const a = before.match(/\S+/g) ?? [];
  const b = after.match(/\S+/g) ?? [];
  const lcs = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const ops = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { ops.push({ type: "equal", text: b[j++] }); i++; }
    else if (i < a.length && (j === b.length || lcs[i + 1][j] >= lcs[i][j + 1])) ops.push({ type: "delete", text: a[i++] });
    else ops.push({ type: "insert", text: b[j++] });
  }
  return ops;
}

// For rendering the output: which of its words are new, and what was removed before each.
export function markChanges(before, after) {
  const added = new Set();
  const removed = {};
  let word = 0;
  for (const op of diffWords(before, after)) {
    if (op.type === "delete") removed[word] = removed[word] ? `${removed[word]} ${op.text}` : op.text;
    else {
      if (op.type === "insert") added.add(word);
      word++;
    }
  }
  return { added, removed, total: word };
}
