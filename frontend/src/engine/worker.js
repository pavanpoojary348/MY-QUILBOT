import { pipeline } from "@huggingface/transformers";
import {
  MODE_PREFIXES,
  MODEL_PRESETS,
  cleanGeneratedText,
  cosineSimilarity,
  hasGrammarSlip,
  introducesNewEntities,
  joinClauses,
  joinUnits,
  pickCandidates,
  preservesDiscourse,
  preservesFrozenWords,
  preservesNegation,
  preservesNumbers,
  splitLongSentenceIntoClauses,
  splitParagraphLines,
} from "./nlp.js";

const DEFAULT_MODEL_ID = MODEL_PRESETS.v7.repo;
const EMBEDDER_MODEL_ID = "Xenova/all-MiniLM-L6-v2";

let pipePromise = null;
let loadedModelId = null;
let embedderPromise = null;

async function getEmbedder(progressCb) {
  if (embedderPromise) return embedderPromise;
  embedderPromise = pipeline("feature-extraction", EMBEDDER_MODEL_ID, {
    dtype: "q8",
    device: "wasm",
    progress_callback: progressCb,
  }).catch((err) => {
    embedderPromise = null;
    throw err;
  });
  return embedderPromise;
}

async function computeSimMap(original, rawCandidates, progressCb) {
  const unique = [...new Set(rawCandidates.map((c) => cleanGeneratedText(c)).filter(Boolean))];
  if (!unique.length) return null;
  try {
    const emb = await getEmbedder(progressCb);
    const out = await emb([original, ...unique], { pooling: "mean", normalize: true });
    const rows = out.tolist();
    const origVec = rows[0];
    const map = {};
    unique.forEach((text, i) => {
      map[text] = cosineSimilarity(origVec, rows[i + 1]);
    });
    return map;
  } catch {
    // Fail open if embedding model cannot load (e.g. offline first time).
    return null;
  }
}

async function getPipeline(modelId, progressCb) {
  if (pipePromise && loadedModelId === modelId) return pipePromise;

  // Release the previous model cleanly when toggling Lite (v7) <-> Full (v9).
  if (pipePromise && loadedModelId !== modelId) {
    const previous = pipePromise;
    pipePromise = null;
    loadedModelId = null;
    previous
      .then((oldGen) => oldGen?.dispose?.())
      .catch(() => {});
  }

  loadedModelId = modelId;
  pipePromise = pipeline("text2text-generation", modelId, {
    dtype: "q8",
    device: "wasm",
    progress_callback: progressCb,
  }).catch((err) => {
    pipePromise = null;
    loadedModelId = null;
    throw err;
  });
  return pipePromise;
}

function generationOptions(mode, level, sampled = false, tempOverride = null) {
  const isExpand = mode === "expand";
  const isShorten = mode === "shorten";
  const baseTemp =
    mode === "creative"
      ? 0.96
      : level === 3
        ? 0.92
        : level === 1
          ? 0.65
          : 0.84;

  return {
    max_new_tokens: isExpand ? 160 : isShorten ? 96 : 128,
    repetition_penalty: 1.15,
    no_repeat_ngram_size: 3,
    do_sample: sampled,
    ...(sampled ? { temperature: tempOverride ?? baseTemp, top_p: 0.92, top_k: 50 } : {}),
  };
}

function sampleSchedule(mode, level, count) {
  const offset = mode === "creative" ? 0.1 : level === 3 ? 0.08 : level === 1 ? -0.1 : 0;
  const bases = [0.58, 0.72, 0.84];
  return bases.slice(0, count).map((t) => Math.max(0.45, Math.min(1.05, Number((t + offset).toFixed(2)))));
}

async function polishCandidate(gen, original, candidate, freezeWords) {
  if (!candidate || candidate.toLowerCase() === original.toLowerCase()) return candidate;
  const out = await gen(`${MODE_PREFIXES.fluency}${candidate}`, {
    max_new_tokens: 140,
    repetition_penalty: 1.1,
    no_repeat_ngram_size: 3,
    do_sample: false,
  });
  const polished = cleanGeneratedText(out?.[0]?.generated_text || "");
  if (!polished) return candidate;
  if (introducesNewEntities(original, polished)) return candidate;
  if (!preservesFrozenWords(polished, freezeWords)) return candidate;
  if (hasGrammarSlip(original, polished)) return candidate;
  if (!preservesNegation(original, polished)) return candidate;
  if (!preservesNumbers(original, polished)) return candidate;
  if (!preservesDiscourse(original, polished)) return candidate;
  return polished;
}

async function paraphraseSingleUnit(
  gen,
  text,
  mode,
  level,
  freezeWords,
  sampleRuns = 3,
  useGreedy = false,
  polishGrammar = false,
  avoid = "",
  semanticCheck = false,
  progressCb = null,
) {
  const prefix = MODE_PREFIXES[mode] ?? MODE_PREFIXES.standard;
  const cleanOriginal = text.trim();
  const prompt = `${prefix}${cleanOriginal}`;
  const raw = [];

  if (useGreedy) {
    const greedyOut = await gen(prompt, generationOptions(mode, level, false));
    if (greedyOut?.[0]?.generated_text) raw.push(greedyOut[0].generated_text);
  }

  for (const temp of sampleSchedule(mode, level, sampleRuns)) {
    const sampledOut = await gen(prompt, generationOptions(mode, level, true, temp));
    if (sampledOut?.[0]?.generated_text) raw.push(sampledOut[0].generated_text);
  }

  let simMap = semanticCheck && mode !== "fluency"
    ? await computeSimMap(cleanOriginal, raw, progressCb)
    : null;

  let picked = pickCandidates(cleanOriginal, raw, mode, level, freezeWords, simMap);

  // One smart fallback retry when every initial candidate matched original or failed guards.
  if (!picked.confident && mode !== "fluency" && sampleRuns > 0) {
    const retryRaw = [...raw];
    for (const temp of [0.86, 0.96]) {
      const retryOut = await gen(prompt, generationOptions(mode, level, true, temp));
      if (retryOut?.[0]?.generated_text) retryRaw.push(retryOut[0].generated_text);
    }
    simMap = semanticCheck
      ? await computeSimMap(cleanOriginal, retryRaw, progressCb)
      : null;
    picked = pickCandidates(cleanOriginal, retryRaw, mode, level, freezeWords, simMap);
  }

  // If the user clicked Re-phrase sentence, prefer a fresh rewrite over the current one.
  if (avoid && picked.alternatives?.length > 1) {
    const avoidNorm = avoid.trim().toLowerCase();
    if (picked.paraphrased.trim().toLowerCase() === avoidNorm) {
      const fresh = picked.alternatives.find((a) => a.trim().toLowerCase() !== avoidNorm);
      if (fresh) picked.paraphrased = fresh;
    }
  }

  // Wire up the "Polish grammar" toggle: run a fast greedy fluency pass on the winner.
  if (polishGrammar && mode !== "fluency" && picked.confident) {
    const polished = await polishCandidate(gen, cleanOriginal, picked.paraphrased, freezeWords);
    if (polished && polished !== picked.paraphrased) {
      picked.alternatives = [polished, ...picked.alternatives.filter((a) => a !== polished)].slice(0, 4);
      picked.paraphrased = polished;
    }
  }

  return {
    original: cleanOriginal,
    ...picked,
    mode,
    engine: "t5",
  };
}

async function paraphraseSentence(
  gen,
  text,
  mode,
  level,
  freezeWords,
  sampleRuns = 3,
  useGreedy = false,
  polishGrammar = false,
  avoid = "",
  semanticCheck = false,
  progressCb = null,
) {
  const cleanOriginal = text.trim();
  // Clause-aware rewriting for dense >=26-word sentences (preserves facts & entities cleanly).
  if (mode !== "fluency" && mode !== "shorten" && mode !== "expand") {
    const clauses = splitLongSentenceIntoClauses(cleanOriginal);
    if (clauses.length > 1) {
      const rewrittenClauses = [];
      let anyChanged = false;
      for (const c of clauses) {
        const res = await paraphraseSingleUnit(
          gen,
          c.text,
          mode,
          level,
          freezeWords.filter((f) => c.text.toLowerCase().includes(f.toLowerCase())),
          Math.min(2, Math.max(1, sampleRuns)),
          useGreedy,
          polishGrammar,
          "",
          semanticCheck,
          progressCb,
        );
        if (res.confident) anyChanged = true;
        rewrittenClauses.push({ text: res.paraphrased, sep: c.sep });
      }
      const joined = cleanGeneratedText(joinClauses(rewrittenClauses));
      if (
        joined &&
        preservesFrozenWords(joined, freezeWords) &&
        !hasGrammarSlip(cleanOriginal, joined) &&
        preservesNumbers(cleanOriginal, joined) &&
        preservesNegation(cleanOriginal, joined) &&
        preservesDiscourse(cleanOriginal, joined)
      ) {
        return {
          original: cleanOriginal,
          paraphrased: joined,
          alternatives: [joined],
          confident: anyChanged && joined.toLowerCase() !== cleanOriginal.toLowerCase(),
          mode,
          engine: "t5",
        };
      }
    }
  }

  return paraphraseSingleUnit(
    gen,
    cleanOriginal,
    mode,
    level,
    freezeWords,
    sampleRuns,
    useGreedy,
    polishGrammar,
    avoid,
    semanticCheck,
    progressCb,
  );
}

self.addEventListener("message", async (event) => {
  const { id, type, payload } = event.data || {};
  const postProgress = (info) => {
    self.postMessage({ id, type: "progress", info });
  };

  try {
    const modelId = payload?.modelId || DEFAULT_MODEL_ID;

    if (type === "load") {
      await getPipeline(modelId, postProgress);
      self.postMessage({ id, type: "loaded", modelId });
      return;
    }

    if (type === "rank-synonyms") {
      const { text, word, candidates = [] } = payload;
      if (!text || !word || candidates.length <= 1) {
        self.postMessage({ id, type: "result", data: { synonyms: candidates } });
        return;
      }
      try {
        const emb = await getEmbedder(postProgress);
        const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const re = new RegExp(`\\b${escaped}\\b`, "i");
        const substituted = candidates.map((syn) =>
          re.test(text) ? text.replace(re, () => syn) : `${text} ${syn}`,
        );
        const out = await emb([text, ...substituted], { pooling: "mean", normalize: true });
        const rows = out.tolist();
        const origVec = rows[0];
        const scored = candidates.map((syn, i) => ({
          syn,
          score: cosineSimilarity(origVec, rows[i + 1]),
        }));
        scored.sort((a, b) => b.score - a.score);
        self.postMessage({ id, type: "result", data: { synonyms: scored.map((x) => x.syn) } });
      } catch {
        self.postMessage({ id, type: "result", data: { synonyms: candidates } });
      }
      return;
    }

    const gen = await getPipeline(modelId, postProgress);

    if (type === "paraphrase") {
      const mode = payload.mode || "standard";
      const level = payload.synonyms_level || 2;
      const res = await paraphraseSentence(
        gen,
        payload.text,
        mode,
        level,
        payload.freeze_words || [],
        3,
        false,
        Boolean(payload.polish_grammar),
        payload.avoid || "",
        Boolean(payload.semantic_check),
        postProgress,
      );
      self.postMessage({ id, type: "result", data: res });
      return;
    }

    if (type === "paraphrase-paragraph") {
      const units = splitParagraphLines(payload.text);
      const sentences = [];
      for (let i = 0; i < units.length; i++) {
        self.postMessage({
          id,
          type: "progress",
          info: { status: "running", done: i, total: units.length },
        });
        const r = await paraphraseSentence(
          gen,
          units[i].text,
          payload.mode || "standard",
          payload.synonyms_level || 2,
          payload.freeze_words || [],
          2,
          false,
          Boolean(payload.polish_grammar),
          "",
          Boolean(payload.semantic_check),
          postProgress,
        );
        sentences.push({ ...r, line: units[i].line });
      }
      const paraphrased = joinUnits(sentences.map((s) => ({ text: s.paraphrased, line: s.line })));
      self.postMessage({
        id,
        type: "result",
        data: {
          original: payload.text,
          paraphrased,
          sentences,
          mode: payload.mode || "standard",
          engine: "t5",
        },
      });
      return;
    }

    if (type === "grammar") {
      const units = splitParagraphLines(payload.text);
      const changes = [];
      for (let i = 0; i < units.length; i++) {
        self.postMessage({
          id,
          type: "progress",
          info: { status: "running", done: i, total: units.length },
        });
        const r = await paraphraseSentence(gen, units[i].text, "fluency", 1, [], 0, true, false);
        const orig = units[i].text.trim();
        const corr = r.paraphrased.trim();
        const changed = corr !== orig;
        changes.push({
          original: orig,
          corrected: corr,
          line: units[i].line,
          changed,
          confident: changed ? r.confident : true,
        });
      }
      const corrected = joinUnits(changes.map((c) => ({ text: c.corrected, line: c.line })));
      self.postMessage({
        id,
        type: "result",
        data: {
          original: payload.text,
          corrected,
          changes,
          confident: changes.every((c) => c.confident),
          engine: "t5",
        },
      });
      return;
    }

    throw new Error(`Unknown worker action: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      type: "error",
      error: err instanceof Error ? err.message : String(err),
    });
  }
});
