import test from "node:test";
import assert from "node:assert/strict";
import {
  cleanGeneratedText,
  extractiveSummarize,
  introducesNewEntities,
  joinUnits,
  localSynonyms,
  pickCandidates,
  preservesFrozenWords,
  splitParagraphLines,
} from "./nlp.js";

test("cleanGeneratedText removes stray artifacts and preserves valid parens", () => {
  assert.equal(cleanGeneratedText("Hello (]) world () [] ."), "Hello world.");
  assert.equal(cleanGeneratedText("Dhoni (born 1981) played cricket."), "Dhoni (born 1981) played cricket.");
  assert.equal(cleanGeneratedText("A quick note ("), "A quick note");
});

test("introducesNewEntities handles contractions, moved I, and invented entities", () => {
  assert.equal(introducesNewEntities("I am very tired.", "Today, I'm exhausted."), false);
  assert.equal(introducesNewEntities("We are happy.", "Today, I am glad."), false); // moved I allowed
  assert.equal(introducesNewEntities("The team finished early.", "Google finished early."), false); // sentence start skipped
  assert.equal(introducesNewEntities("The team finished early.", "The team at Google finished early."), true);
  assert.equal(introducesNewEntities("He scored 50 runs.", "He scored 75 runs."), true);
  assert.equal(introducesNewEntities("Ravi arrived late.", "In the evening, Ravi arrived late."), false);
});

test("preservesFrozenWords enforces case-insensitive substring presence", () => {
  assert.equal(preservesFrozenWords("OpenQuil works offline.", ["openquil"]), true);
  assert.equal(preservesFrozenWords("The app works offline.", ["OpenQuil"]), false);
});

test("pickCandidates filters invalid candidates and prefers changed output", () => {
  const res = pickCandidates(
    "The team finished early.",
    [
      "The team finished early.",
      "The team at Acme finished early.",
      "The group completed the work ahead of schedule.",
    ],
    "standard",
    2,
    [],
  );
  assert.equal(res.confident, true);
  assert.equal(res.paraphrased, "The group completed the work ahead of schedule.");
});

test("splitParagraphLines and joinUnits preserve blank line breaks", () => {
  const input = "First sentence. Second one.\n\nThird sentence.";
  const units = splitParagraphLines(input);
  assert.equal(units.length, 3);
  assert.equal(units[0].line, 0);
  assert.equal(units[2].line, 2);
  assert.equal(joinUnits(units), input);
});

test("extractiveSummarize returns concise paragraph or bullets", () => {
  const doc =
    "Solar energy reduces electricity bills over time. " +
    "Panels convert sunlight directly into usable power for homes. " +
    "Modern batteries store extra energy for nighttime use. " +
    "Many governments also offer clean energy incentives for households.";
  const para = extractiveSummarize(doc, "short", "paragraph");
  assert.ok(para.summary_words < para.original_words);
  const bullets = extractiveSummarize(doc, "medium", "bullets");
  assert.ok(bullets.summary.includes("• "));
});

test("localSynonyms handles punctuation and casing", () => {
  assert.ok(localSynonyms("Happy!").includes("glad"));
  assert.deepEqual(localSynonyms("zzznonexistent"), []);
});
