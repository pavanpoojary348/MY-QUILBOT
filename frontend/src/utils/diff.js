// Word-level LCS diff: [{ type: "equal" | "insert" | "delete", text }]
const MAX_LCS_CELLS = 2_000_000;
const MAX_UINT16_INDEX = 65534;

export function diffWords(before, after) {
  const a = before.match(/\S+/g) ?? [];
  const b = after.match(/\S+/g) ?? [];
  // Trim common prefix/suffix first to cut matrix size and avoid DoS freezes on huge pastes.
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) suffix++;

  const midA = a.slice(prefix, a.length - suffix);
  const midB = b.slice(prefix, b.length - suffix);
  const ops = a.slice(0, prefix).map((text) => ({ type: "equal", text }));

  if (midA.length > MAX_UINT16_INDEX || midB.length > MAX_UINT16_INDEX || midA.length * midB.length > MAX_LCS_CELLS) {
    for (const text of midA) ops.push({ type: "delete", text });
    for (const text of midB) ops.push({ type: "insert", text });
  } else {
    const lcs = Array.from({ length: midA.length + 1 }, () => new Uint16Array(midB.length + 1));
    for (let i = midA.length - 1; i >= 0; i--)
      for (let j = midB.length - 1; j >= 0; j--)
        lcs[i][j] = midA[i] === midB[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    let i = 0, j = 0;
    while (i < midA.length || j < midB.length) {
      if (i < midA.length && j < midB.length && midA[i] === midB[j]) { ops.push({ type: "equal", text: midB[j++] }); i++; }
      else if (i < midA.length && (j === midB.length || lcs[i + 1][j] >= lcs[i][j + 1])) ops.push({ type: "delete", text: midA[i++] });
      else ops.push({ type: "insert", text: midB[j++] });
    }
  }

  for (let k = a.length - suffix; k < a.length; k++) ops.push({ type: "equal", text: a[k] });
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
