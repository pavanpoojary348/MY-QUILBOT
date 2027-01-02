import path from "node:path";
import { env, pipeline } from "../frontend/node_modules/@huggingface/transformers/dist/transformers.node.mjs";
import {
  MODE_PREFIXES,
  cleanGeneratedText,
  hasGrammarSlip,
  introducesNewEntities,
  pickCandidates,
  preservesNegation,
  preservesNumbers,
} from "../frontend/src/engine/nlp.js";

env.allowRemoteModels = false;
env.localModelPath = path.resolve("models");

const TESTS = [
  {
    label: "Manchester City (real test)",
    text: "Manchester City is a Premier League club currently sitting 2nd in the 2026-27 table, managed by Enzo Maresca, and preparing for a key match against Tottenham Hotspur on 3 January 2027.",
    modes: ["standard", "formal", "simple", "creative", "shorten", "expand"],
  },
  {
    label: "Project update",
    text: "The team finished the project ahead of schedule and everyone was happy with the final results.",
    modes: ["formal", "simple", "creative", "shorten", "expand"],
  },
  {
    label: "Academic line",
    text: "Despite the heavy rain, the team decided to continue the match because the tournament schedule could not be delayed.",
    modes: ["formal", "simple", "creative", "shorten", "expand"],
  },
  {
    label: "Grammar fix",
    text: "she go to school every days.",
    modes: ["fluency"],
  },
];

function tempsFor(mode, count) {
  const offset = mode === "creative" ? 0.1 : 0;
  return [0.58, 0.72, 0.84].slice(0, count).map((t) => Math.max(0.45, Math.min(1.05, Number((t + offset).toFixed(2)))));
}

async function runModel(folderName) {
  console.log(`\n=== ${folderName} ===`);
  const t0 = Date.now();
  const gen = await pipeline("text2text-generation", folderName, { dtype: "q8" });
  console.log(`Loaded in ${Date.now() - t0} ms`);

  for (const item of TESTS) {
    console.log(`\n[${item.label}] ${item.text}`);
    for (const mode of item.modes) {
      const prefix = MODE_PREFIXES[mode];
      const s = Date.now();
      const raw = [];
      if (mode === "fluency") {
        const out = await gen(`${prefix}${item.text}`, {
          max_new_tokens: 128,
          repetition_penalty: 1.15,
          no_repeat_ngram_size: 3,
          do_sample: false,
        });
        if (out?.[0]?.generated_text) raw.push(out[0].generated_text);
      } else {
        for (const temp of tempsFor(mode, 3)) {
          const out = await gen(`${prefix}${item.text}`, {
            max_new_tokens: mode === "expand" ? 160 : mode === "shorten" ? 96 : 128,
            repetition_penalty: 1.15,
            no_repeat_ngram_size: 3,
            do_sample: true,
            temperature: temp,
            top_p: 0.92,
            top_k: 50,
          });
          if (out?.[0]?.generated_text) raw.push(out[0].generated_text);
        }
      }
      const picked = pickCandidates(item.text, raw, mode, 2, []);
      let finalOut = picked.paraphrased;
      if (mode !== "fluency" && picked.confident) {
        const pol = await gen(`${MODE_PREFIXES.fluency}${finalOut}`, {
          max_new_tokens: 140,
          repetition_penalty: 1.1,
          no_repeat_ngram_size: 3,
          do_sample: false,
        });
        const cleaned = cleanGeneratedText(pol?.[0]?.generated_text || "");
        if (
          cleaned &&
          !introducesNewEntities(item.text, cleaned) &&
          !hasGrammarSlip(item.text, cleaned) &&
          preservesNegation(item.text, cleaned) &&
          preservesNumbers(item.text, cleaned)
        ) {
          finalOut = cleaned;
        }
      }
      const ms = Date.now() - s;
      console.log(`  ${mode.padEnd(8)} (${ms} ms, ok=${picked.confident}): ${finalOut}`);
    }
  }
  await gen.dispose?.();
}

const targets = process.argv.slice(2);
for (const t of targets.length ? targets : ["paraphraser-v7-onnx-web", "paraphraser-v8-onnx-web"]) {
  await runModel(t);
}
