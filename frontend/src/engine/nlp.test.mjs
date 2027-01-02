import test from "node:test";
import assert from "node:assert/strict";
import {
  cleanGeneratedText,
  cosineSimilarity,
  extractiveSummarize,
  hasGrammarSlip,
  introducesNewEntities,
  joinClauses,
  joinUnits,
  localSynonyms,
  pickCandidates,
  preservesDiscourse,
  preservesFrozenWords,
  preservesNegation,
  preservesNumbers,
  splitLongSentenceIntoClauses,
  splitParagraphLines,
} from "./nlp.js";
import { diffWords } from "../utils/diff.js";
import { repeatedSentenceStarters } from "../utils/text.js";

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
  // Bullet glyph must not inflate summary_words.
  const actualBulletWords = bullets.summary.replace(/^•\s*/gm, "").trim().split(/\s+/).length;
  assert.equal(bullets.summary_words, actualBulletWords);
});

test("extractiveSummarize prioritizes topic sentence for short summaries", () => {
  const doc =
    "Artificial intelligence is transforming education by helping students learn at their own pace. " +
    "Adaptive platforms analyze where a learner struggles and offer targeted practice immediately. " +
    "Teachers also save hours on routine grading, allowing them to spend more time mentoring students one-on-one. " +
    "However, responsible adoption requires clear academic integrity guidelines, equitable access to devices, and careful attention to student privacy.";
  const shortSum = extractiveSummarize(doc, "short", "paragraph");
  assert.ok(shortSum.summary.startsWith("Artificial intelligence is transforming education"));
});

test("hasGrammarSlip catches neural auxiliary, repeat, and punctuation slips", () => {
  assert.equal(
    hasGrammarSlip(
      "Manchester City is preparing for a match.",
      "Manchester City is has preparing for a match.",
    ),
    true,
  );
  assert.equal(
    hasGrammarSlip(
      "The club is preparing for a match.",
      "The club is funding a new academy.",
    ),
    false,
  );
  assert.equal(hasGrammarSlip("The team won.", "The the team won."), true);
  assert.equal(hasGrammarSlip("She left and stayed.", "She left and but stayed."), true);
  assert.equal(hasGrammarSlip("Hello world.", "Hello ,. world."), true);
  assert.equal(hasGrammarSlip("He had had enough.", "He had had enough."), false);
  assert.equal(hasGrammarSlip("It has funding for research.", "It has funding for research."), false);
});

test("pickCandidates rejects slipped edits and prefers substantive clean rewrites", () => {
  const slipped = pickCandidates(
    "Manchester City is a Premier League club preparing for a key match against Tottenham Hotspur.",
    [
      "Manchester City is a Premier League club has preparing for a key match against Tottenham Hotspur.",
      "Manchester City is a Premier League club getting ready for a key match against Tottenham Hotspur.",
    ],
    "standard",
    2,
    [],
  );
  assert.equal(slipped.confident, true);
  assert.ok(slipped.paraphrased.includes("getting ready"));
});

test("preservesNegation and preservesNumbers block polarity flips and dropped years", () => {
  assert.equal(preservesNegation("The schedule could not be delayed.", "The schedule was delayed."), false);
  assert.equal(preservesNegation("The schedule could not be delayed.", "There was no delay in the schedule."), true);
  assert.equal(preservesNegation("Manchester City sits 2nd.", "Manchester City won't play."), false);
  assert.equal(preservesNumbers("Match on 3 January 2027 in 2026-27.", "Match on 3 January 2027 in 2026-27."), true);
  assert.equal(preservesNumbers("Match on 3 January 2027.", "Match on January 3rd."), false);
});

test("splitLongSentenceIntoClauses chunks dense sentences cleanly", () => {
  const long =
    "Manchester City is a Premier League club currently sitting 2nd in the 2026-27 table, managed by Enzo Maresca, and preparing for a key match against Tottenham Hotspur on 3 January 2027.";
  const clauses = splitLongSentenceIntoClauses(long);
  assert.ok(clauses.length >= 2);
  assert.equal(joinClauses(clauses), long);

  const short = "The team finished early.";
  assert.equal(splitLongSentenceIntoClauses(short).length, 1);
});

test("cosineSimilarity and simMap filter meaning drift", () => {
  assert.equal(Math.round(cosineSimilarity([1, 0], [1, 0]) * 100), 100);
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
  const res = pickCandidates(
    "The team finished early.",
    ["The group completed the project ahead of time.", "Dogs bark loudly at night."],
    "standard",
    2,
    [],
    {
      "The group completed the project ahead of time.": 0.89,
      "Dogs bark loudly at night.": 0.12,
    },
  );
  assert.equal(res.confident, true);
  assert.equal(res.paraphrased, "The group completed the project ahead of time.");
});

test("preservesDiscourse rejects contrast-to-cause inversions", () => {
  assert.equal(
    preservesDiscourse(
      "Despite the heavy rain, the team continued the match.",
      "Due to the heavy rain, the team continued the match.",
    ),
    false,
  );
  assert.equal(
    preservesDiscourse(
      "Despite the heavy rain, the team continued the match.",
      "Although it rained heavily, the team continued the match.",
    ),
    true,
  );
  assert.equal(
    preservesDiscourse(
      "Despite the heavy rain, the team continued the match.",
      "The team continued the match.",
    ),
    false,
  );
  assert.equal(
    preservesDiscourse(
      "Despite the heavy rain, the team continued the match because the schedule was tight.",
      "The team continued the match because the schedule was tight.",
    ),
    false,
  );
  assert.equal(
    preservesDiscourse(
      "The team left early because the storm arrived.",
      "The team left early although the storm arrived.",
    ),
    false,
  );
  assert.equal(
    preservesDiscourse("The team finished early.", "The group wrapped up ahead of schedule."),
    true,
  );
});

test("localSynonyms handles punctuation, casing, and Object.prototype keys", () => {
  assert.ok(localSynonyms("Happy!").includes("glad"));
  assert.deepEqual(localSynonyms("zzznonexistent"), []);
  assert.deepEqual(localSynonyms("constructor"), []);
  assert.deepEqual(localSynonyms("toString"), []);
  assert.deepEqual(localSynonyms("__proto__"), []);
});

test("repeatedSentenceStarters ignores Object.prototype keys", () => {
  const starters = repeatedSentenceStarters([
    "Constructor builds objects.",
    "Constructor initializes fields.",
    "Constructor returns an instance.",
    "ToString prints text.",
  ]);
  assert.deepEqual(starters, [["constructor", 3]]);
});

test("diffWords handles common prefix/suffix and large inputs safely", () => {
  const ops = diffWords("The quick brown fox jumps.", "The fast brown fox jumps.");
  assert.deepEqual(ops, [
    { type: "equal", text: "The" },
    { type: "delete", text: "quick" },
    { type: "insert", text: "fast" },
    { type: "equal", text: "brown" },
    { type: "equal", text: "fox" },
    { type: "equal", text: "jumps." },
  ]);
  const bigA = Array.from({ length: 1500 }, (_, i) => `a${i}`).join(" ");
  const bigB = Array.from({ length: 1500 }, (_, i) => `b${i}`).join(" ");
  const bigOps = diffWords(bigA, bigB);
  assert.equal(bigOps.filter((o) => o.type === "delete").length, 1500);
  assert.equal(bigOps.filter((o) => o.type === "insert").length, 1500);
});
