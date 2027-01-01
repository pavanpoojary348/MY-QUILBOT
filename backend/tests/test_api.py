"""Fast tests: no torch, transformers, or model downloads."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


class FakeTokenizer:
    """Passes text straight through so the fake model can transform it."""
    length = 10

    def __call__(self, text, **kwargs):
        class Batch(dict):
            input_ids = SimpleNamespace(shape=(1, FakeTokenizer.length))
        return Batch(input_ids=text)

    def batch_decode(self, outputs, **kwargs):
        return list(outputs)


class FakeModel:
    calls = 0

    def generate(self, input_ids, num_return_sequences=None, **kwargs):
        FakeModel.calls += 1
        if num_return_sequences:  # paraphraser
            return ["A feline rested on a rug."] * num_return_sequences
        return [t.removeprefix("grammar: ") for t in input_ids]  # grammar echo


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    models = {
        "paraphraser": (FakeTokenizer(), FakeModel()),
        "grammar": (FakeTokenizer(), FakeModel()),
        "fill_mask": lambda s, top_k: [{"token_str": "glad", "score": 0.9}],
    }
    FakeModel.calls = 0
    FakeTokenizer.length = 10
    monkeypatch.setattr(main, "get_model", models.__getitem__)
    monkeypatch.setattr(main, "inference_mode", nullcontext)
    monkeypatch.setattr(main, "semantic_similarities", lambda o, c: [0.95] * len(c))
    monkeypatch.setattr(main, "get_wordnet_candidates", lambda w: {"glad", "felicitous"})
    monkeypatch.setattr(main, "filter_contradictions", lambda o, c: c)


def test_split_sentences():
    assert main.split_sentences("Dr. Rao came. He left!") == ["Dr. Rao came.", "He left!"]
    assert main.split_sentences("one. two.", require_capital=False) == ["one.", "two."]
    assert main.split_sentences("   ") == []


def test_word_overlap():
    assert main.word_overlap("a b", "A B") == 1.0
    assert main.word_overlap("a b", "b c") == pytest.approx(1 / 3)
    assert main.word_overlap("", "a") == 0.0


def test_introduces_new_entities():
    assert main.introduces_new_entities("we met", "we met Ravi")
    assert main.introduces_new_entities("we met", "we met 2 times")
    assert not main.introduces_new_entities("we met Ravi", "Ravi and we met Ravi")
    assert not main.introduces_new_entities("I am very happy today.", "Today, I feel glad.")
    assert not main.introduces_new_entities("I'm happy today.", "Today, I'm glad.")
    assert not main.introduces_new_entities("Ravi met us.", "We met Ravi.")
    assert main.introduces_new_entities("We are happy.", "Today, I am glad.")
    assert not main.introduces_new_entities("It works.", "It works. Please check it.")
    assert main.introduces_new_entities("Dr. Rao came.", "Dr. Rao met Ravi.")


def test_pick_best():
    picked = main.pick_best([("x", 0.5, 0.9), ("y", 0.2, 0.9), ("z", 0.2, 0.5)], "o")
    assert picked[0] == "y"
    assert main.pick_best([("same", 1.0, 1.0)], "same") is None


def test_root_and_health():
    assert client.get("/").status_code == 200
    body = client.get("/health").json()
    assert body["status"] == "ok" and set(body["models"]) == set(main.LOADERS)


def test_paraphrase_is_batched():
    body = client.post("/paraphrase", json={"text": "The cat sat on the mat."}).json()
    assert body["confident"] and body["paraphrased"] == "A feline rested on a rug."
    # Two batched calls: beam search + calibrated sampling (not 1 call per candidate).
    assert FakeModel.calls == 2


def test_too_long_sentence_is_kept():
    FakeTokenizer.length = 500
    body = client.post("/paraphrase", json={"text": "long one"}).json()
    assert body == {"original": "long one", "paraphrased": "long one", "confident": False, "alternatives": []}


def test_paragraph_keeps_line_breaks():
    body = client.post("/paraphrase-paragraph", json={"text": "The cat sat.\n\nThe dog ran."}).json()
    assert body["paraphrased"].count("\n") == 2 and len(body["sentences"]) == 2


def test_grammar_handles_long_text():
    text = " ".join(f"This is sentence {i}." for i in range(200))
    body = client.post("/grammar", json={"text": text}).json()
    assert body["corrected"] == text and body["confident"]
    assert FakeModel.calls == 25


def test_synonyms_and_missing_word():
    ok = client.post("/synonyms", json={"text": "I am happy.", "word": "happy"}).json()
    assert ok["synonyms"] == ["glad"]
    missing = client.post("/synonyms", json={"text": "I am sad.", "word": "happy"})
    assert missing.status_code == 200 and missing.json()["synonyms"] == []


@pytest.mark.parametrize("path,text", [
    ("/grammar", ""), ("/grammar", "   "), ("/paraphrase", "a" * 1001),
    ("/paraphrase-paragraph", "a" * 5001),
])
def test_validation(path, text):
    assert client.post(path, json={"text": text}).status_code == 422


def test_missing_weights_returns_503(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "nope")
    monkeypatch.setattr(main, "_models", {})
    response = client.post("/paraphrase", json={"text": "Hello there."})
    assert response.status_code == 503 and "PARAPHRASER_MODEL_PATH" in response.json()["detail"]


def fake_candidates(monkeypatch, *texts):
    monkeypatch.setattr(main, "generate_candidates",
                        lambda s, *a: [(t, main.word_overlap(s, t), 0.95) for t in texts])


def test_modes_and_levels():
    assert main.mode_settings("creative")["temperature"] > main.mode_settings("fluency")["temperature"]
    low, high = main.mode_settings(level=1), main.mode_settings(level=3)
    assert low["similarity_min"] > high["similarity_min"] and low["overlap_max"] > high["overlap_max"]
    assert client.post("/paraphrase", json={"text": "Hi.", "mode": "pirate"}).status_code == 422


def test_shorten_rejects_longer_text(monkeypatch):
    fake_candidates(monkeypatch, "A small cat was resting upon one very old rug today.", "A cat rested.")
    assert main.paraphrase("The cat sat on the mat.", "shorten") == ["A cat rested."]


def test_freeze_words(monkeypatch):
    fake_candidates(monkeypatch, "Our staff adore acme cloud.", "Our staff adore the service.")
    body = client.post("/paraphrase", json={"text": "We love Acme Cloud.", "freeze_words": ["ACME CLOUD"]}).json()
    assert body["alternatives"] == ["Our staff adore Acme Cloud."]


def test_three_distinct_alternatives(monkeypatch):
    fake_candidates(monkeypatch, "A dog ran to the door.", "a dog ran to the door!", "Some hound sprinted to the door.",
                    "One puppy dashed to the door.", "That pup bolted to the door.")
    result = main.paraphrase("The cat sat on the mat.")
    assert len(result) == 3 and len({t.lower().strip(".!") for t in result}) == 3


@pytest.mark.parametrize("length,count", [("short", 2), ("medium", 4), ("long", 6)])
def test_summarize_lengths(monkeypatch, length, count):
    monkeypatch.setattr(main, "embed", lambda s: [[1.0, i / 10] for i in range(len(s))])
    text = " ".join(f"Point number {i}." for i in range(10))
    body = client.post("/summarize", json={"text": text, "length": length, "format": "bullets"}).json()
    assert body["summary"].count("•") == count and body["summary_words"] < body["original_words"]


def test_summarize_one_sentence():
    body = client.post("/summarize", json={"text": "Only one."}).json()
    assert body["summary"] == "Only one."


def test_grammar_changes_and_capabilities():
    changes = client.post("/grammar", json={"text": "One here.\n\nTwo here."}).json()["changes"]
    assert [c["line"] for c in changes] == [0, 2] and not changes[0]["changed"]
    assert client.get("/health").json()["capabilities"]["ai_detection"] is False


def test_x_rewrite_engine_header_set():
    r1 = client.post("/paraphrase", json={"text": "The cat sat on the mat."})
    assert r1.headers.get("X-Rewrite-Engine") == "t5"
    r2 = client.post("/paraphrase-paragraph", json={"text": "The cat sat.\nThe dog ran."})
    assert r2.headers.get("X-Rewrite-Engine") == "t5"
    r3 = client.post("/grammar", json={"text": "One here."})
    assert r3.headers.get("X-Rewrite-Engine") == "t5"
    r4 = client.post("/synonyms", json={"text": "I am happy.", "word": "happy"})
    assert r4.headers.get("X-Rewrite-Engine") == "t5"
    r5 = client.post("/summarize", json={"text": "Only one."})
    assert r5.headers.get("X-Rewrite-Engine") == "t5"


def test_capabilities_reflects_ml_deps_and_engines(monkeypatch):
    monkeypatch.setattr(main, "_ml_deps", lambda: {
        "paraphrase": False, "grammar": False, "synonyms": False, "summarize": False
    })
    monkeypatch.setattr(main.providers, "provider_status", lambda t5_ok: {
        "default_engine": "auto",
        "active_engine": "t5",
        "available_engines": {
            "t5": {"ready": False, "label": "Local T5 (offline)", "model": "paraphraser-v6"},
            "ollama": {"ready": False, "label": "Ollama (offline LLM)", "model": "qwen2.5:3b"},
            "openai_compat": {"ready": False, "label": "Cloud API (free tier)", "model": None},
        },
    })
    caps = client.get("/capabilities").json()
    assert caps["paraphrase"] is False
    assert caps["grammar"] is False
    assert caps["synonyms"] is False
    assert caps["summarize"] is False


def test_paraphrase_paragraph_batches_llm_calls(monkeypatch):
    calls = []

    def fake_batch(engine, sentences, mode, level, freeze_words):
        calls.append((engine, sentences))
        return [["Today, I feel glad."], ["We celebrated the result."]]

    monkeypatch.setattr(main.providers, "fallback_chain", lambda req, t5_ok: ["openai_compat"])
    monkeypatch.setattr(main.providers, "llm_paraphrase_batch", fake_batch)
    res = client.post("/paraphrase-paragraph", json={"text": "I am happy today. We liked the result."})
    assert res.status_code == 200
    assert res.headers.get("X-Rewrite-Engine") == "openai_compat"
    assert len(calls) == 1 and len(calls[0][1]) == 2
    assert res.json()["sentences"][0]["paraphrased"] == "Today, I feel glad."


def test_grammar_batches_llm_calls(monkeypatch):
    calls = []

    def fake_batch(engine, chunks):
        calls.append((engine, chunks))
        return ["She goes to school.", "He does not like it."]

    monkeypatch.setattr(main.providers, "fallback_chain", lambda req, t5_ok: ["openai_compat"])
    monkeypatch.setattr(main.providers, "llm_grammar_batch", fake_batch)
    res = client.post("/grammar", json={"text": "She go to school. He dont likes it."})
    assert res.status_code == 200
    assert res.headers.get("X-Rewrite-Engine") == "openai_compat"
    assert len(calls) == 1 and len(calls[0][1]) == 2


def test_auto_mode_falls_back_when_cloud_fails(monkeypatch):
    monkeypatch.setattr(main.providers, "fallback_chain", lambda req, t5_ok: ["openai_compat", "t5"])
    monkeypatch.setattr(main.providers, "llm_paraphrase",
                        lambda *a, **k: (_ for _ in ()).throw(main.providers.ProviderError("down")))
    res = client.post("/paraphrase", json={"text": "The cat sat on the mat."})
    assert res.status_code == 200
    assert res.headers.get("X-Rewrite-Engine") == "t5"
    assert res.json()["confident"] is True


def test_paraphraser_mode_prefixes_autodetect(monkeypatch, tmp_path):
    seen_prompts = []

    class CaptureTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            seen_prompts.append(text)
            return super().__call__(text, **kwargs)

    monkeypatch.setattr(main, "get_model", lambda name: (CaptureTokenizer(), FakeModel()))
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path)
    monkeypatch.delenv("PARAPHRASER_MODE_PREFIXES", raising=False)
    monkeypatch.setattr(main, "_meta_cache", {"key": None, "mode_prefixes": False, "version": None})

    # Legacy v6 (no metadata file): always uses "paraphrase: "
    main.generate_candidates("The cat sat.", mode="formal")
    assert seen_prompts[-1] == "paraphrase: The cat sat."
    assert client.get("/health").json()["paraphraser_mode_prefixes"] is False

    # v7 (with my_quilbot_meta.json): uses true mode control prefixes
    (tmp_path / "my_quilbot_meta.json").write_text('{"version": 7, "mode_prefixes": true}', encoding="utf-8")
    main.generate_candidates("The cat sat.", mode="formal")
    main.generate_candidates("The cat sat.", mode="simple")
    main.generate_candidates("The cat sat.", mode="standard")
    assert seen_prompts[-3:] == ["formal: The cat sat.", "simple: The cat sat.", "paraphrase: The cat sat."]
    assert client.get("/health").json()["paraphraser_mode_prefixes"] is True

    # Env override forces off even when metadata exists
    monkeypatch.setenv("PARAPHRASER_MODE_PREFIXES", "0")
    main.generate_candidates("The cat sat.", mode="formal")
    assert seen_prompts[-1] == "paraphrase: The cat sat."


def test_candidate_score_balances_meaning_and_mode_length():
    orig = "The team completed the project early."
    high_sim = ("Our team finished the project ahead of schedule.", 0.45, 0.94)
    drifting = ("Groups wrap stuff up quick.", 0.15, 0.85)
    assert main._candidate_score(orig, high_sim) > main._candidate_score(orig, drifting)

    short_c = ("Team finished early.", 0.40, 0.90)
    long_c = ("Our entire team successfully finished the assigned project well ahead of schedule.", 0.40, 0.90)
    assert main._candidate_score(orig, short_c, mode="shorten") > main._candidate_score(orig, long_c, mode="shorten")
    assert main._candidate_score(orig, long_c, mode="expand") > main._candidate_score(orig, short_c, mode="expand")


def test_polish_grammar_single_and_paragraph(monkeypatch):
    def fake_grammar_batch(engine, items):
        return [s.replace("dont", "doesn't") for s in items]

    monkeypatch.setattr(main.providers, "fallback_chain", lambda req, t5_ok: ["openai_compat"])
    monkeypatch.setattr(main.providers, "llm_paraphrase", lambda *a, **k: ["He dont like rain."])
    monkeypatch.setattr(main.providers, "llm_grammar_batch", fake_grammar_batch)
    res = client.post("/paraphrase", json={"text": "He dislikes the rain.", "polish_grammar": True})
    assert res.status_code == 200
    assert res.json()["paraphrased"] == "He doesn't like rain."

    # Duplicate sentences in a paragraph must NOT collapse during downstream grammar polish.
    monkeypatch.setattr(main.providers, "llm_paraphrase_batch", lambda *a, **k: [["He dont like it."], ["He dont like it."]])
    p_res = client.post("/paraphrase-paragraph", json={"text": "One sentence. Two sentence.", "polish_grammar": True})
    assert p_res.status_code == 200
    assert [s["paraphrased"] for s in p_res.json()["sentences"]] == ["He doesn't like it.", "He doesn't like it."]


def test_nli_contradiction_gate_filters_flips(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(main, "inference_mode", nullcontext)
    monkeypatch.delenv("NLI_ENABLED", raising=False)

    class FakeNLI:
        model = SimpleNamespace(config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

        def predict(self, pairs, apply_softmax=True):
            out = []
            for a, b in pairs:
                if "despite" in (a + b).lower():
                    out.append([0.92, 0.05, 0.03])
                else:
                    out.append([0.04, 0.90, 0.06])
            return out

    monkeypatch.setattr(main, "get_model", lambda name: FakeNLI())
    kept = main.filter_contradictions(
        "I am very happy because I got a new job.",
        ["Despite having a new job, I am very happy.", "I am happy because I landed a new job."],
    )
    assert kept == ["I am happy because I landed a new job."]

    # Graceful fail-open when NLI is unavailable.
    def broken_get(name):
        raise main.ModelUnavailable("offline")

    monkeypatch.setattr(main, "get_model", broken_get)
    raw = ["One option.", "Two option."]
    assert main.filter_contradictions("Source.", raw) == raw


def test_clean_generated_text_strips_broken_brackets():
    assert main._clean_generated_text("MS Dhoni (]) is an Indian cricketer .") == "MS Dhoni is an Indian cricketer."
    assert main._clean_generated_text("He played ( ) well [] today , right ?") == "He played well today, right?"
    assert main._clean_generated_text("MS Dhoni (born 1981) led India.") == "MS Dhoni (born 1981) led India."


def test_load_paraphraser_uses_hf_model_repo_when_local_missing(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing")
    monkeypatch.setenv("HF_MODEL_REPO", "pavanpoojary348/my-quilbot-paraphraser-v8")
    downloaded = tmp_path / "hf-cache"
    downloaded.mkdir()
    monkeypatch.setattr(main, "_download_hf_model", lambda repo: downloaded)
    monkeypatch.setattr(main, "_load_t5", lambda path, use_gpu=True: ("tok", path))
    assert main._load_paraphraser() == ("tok", str(downloaded))
    assert main.MODEL_PATH == downloaded
