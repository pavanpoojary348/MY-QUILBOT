import { pipeline } from "@huggingface/transformers";
import {
  MODE_PREFIXES,
  joinUnits,
  pickCandidates,
  splitParagraphLines,
} from "./nlp.js";

const DEFAULT_MODEL_ID = "powerkick/openquil-paraphraser-v8-onnx";

let pipePromise = null;
let loadedModelId = null;

async function getPipeline(modelId, progressCb) {
  if (pipePromise && loadedModelId === modelId) return pipePromise;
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

function generationOptions(mode, level, sampled = false) {
  const isExpand = mode === "expand";
  const isShorten = mode === "shorten";
  const temp =
    mode === "creative"
      ? 0.95
      : level === 3
        ? 0.92
        : level === 1
          ? 0.65
          : 0.85;

  return {
    max_new_tokens: isExpand ? 160 : isShorten ? 96 : 128,
    repetition_penalty: 1.15,
    no_repeat_ngram_size: 3,
    do_sample: sampled,
    ...(sampled ? { temperature: temp, top_p: 0.92, top_k: 50 } : {}),
  };
}

async function paraphraseSentence(gen, text, mode, level, freezeWords, sampleRuns = 3, useGreedy = false) {
  const prefix = MODE_PREFIXES[mode] ?? MODE_PREFIXES.standard;
  const prompt = `${prefix}${text.trim()}`;
  const raw = [];

  if (useGreedy) {
    const greedyOut = await gen(prompt, generationOptions(mode, level, false));
    if (greedyOut?.[0]?.generated_text) raw.push(greedyOut[0].generated_text);
  }

  for (let i = 0; i < sampleRuns; i++) {
    const sampledOut = await gen(prompt, generationOptions(mode, level, true));
    if (sampledOut?.[0]?.generated_text) raw.push(sampledOut[0].generated_text);
  }

  const picked = pickCandidates(text, raw, mode, level, freezeWords);
  return {
    original: text.trim(),
    ...picked,
    mode,
    engine: "t5",
  };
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
      self.postMessage({ id, type: "loaded", modelId, version: 8 });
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
        const r = await paraphraseSentence(gen, units[i].text, "fluency", 1, [], 0, true);
        const orig = units[i].text.trim();
        const corr = r.paraphrased.trim();
        const changed = corr.toLowerCase() !== orig.toLowerCase();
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
