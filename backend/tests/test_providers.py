"""Unit tests for pluggable offline/online providers (stdlib unittest, pytest-compatible)."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import providers  # noqa: E402


class TestProviders(unittest.TestCase):
    def test_extract_json_handles_code_fence_and_prose(self):
        raw = 'Here you go:\n```json\n{"alternatives": ["a", "b", "c"]}\n```'
        parsed = providers._extract_json_object(raw)
        self.assertEqual(parsed["alternatives"], ["a", "b", "c"])

    def test_invalid_url_scheme_rejected(self):
        with self.assertRaises(providers.ProviderError):
            providers._validate_http_url("file:///etc/passwd")
        self.assertEqual(
            providers._validate_http_url("http://127.0.0.1:11434/"),
            "http://127.0.0.1:11434",
        )

    def test_resolve_engine_precedence(self):
        with mock.patch.dict(os.environ, {"REWRITE_ENGINE": "auto", "LLM_API_KEY": "test-key"}, clear=False):
            self.assertEqual(providers.resolve_engine(None, t5_available=True, check_ollama=False), "openai_compat")

        with mock.patch.dict(os.environ, {"REWRITE_ENGINE": "auto", "LLM_API_KEY": ""}, clear=False):
            with mock.patch.object(providers, "probe_ollama", return_value=True):
                self.assertEqual(providers.resolve_engine(None, t5_available=True), "ollama")
            with mock.patch.object(providers, "probe_ollama", return_value=False):
                self.assertEqual(providers.resolve_engine(None, t5_available=True), "t5")

        self.assertEqual(providers.resolve_engine("t5", t5_available=False), "t5")
        with self.assertRaises(providers.ProviderError):
            providers.resolve_engine("bogus", t5_available=True)

    def test_provider_status_never_leaks_api_key(self):
        secret = "super-secret-groq-key-123"
        with mock.patch.dict(os.environ, {"REWRITE_ENGINE": "auto", "LLM_API_KEY": secret}, clear=False):
            with mock.patch.object(providers, "probe_ollama", return_value=False):
                st = providers.provider_status(t5_available=False)
        serialized = json.dumps(st)
        self.assertNotIn(secret, serialized)
        self.assertEqual(st["active_engine"], "openai_compat")
        self.assertTrue(st["available_engines"]["openai_compat"]["ready"])
        self.assertFalse(st["available_engines"]["t5"]["ready"])

    def test_llm_paraphrase_dedupes_and_caps_at_3(self):
        fake = json.dumps(
            {"alternatives": ["One rewrite.", "one rewrite", "Two rewrite.", "Three rewrite.", "Four rewrite."]}
        )
        with mock.patch.object(providers, "_chat_completion", return_value=fake):
            out = providers.llm_paraphrase("ollama", "Original.", mode="formal", level=3, freeze_words=["Original"])
        self.assertEqual(out, ["One rewrite.", "Two rewrite.", "Three rewrite."])

    def test_llm_grammar_and_summarize_parse(self):
        with mock.patch.object(providers, "_chat_completion", return_value='{"corrected": "She goes to school."}'):
            self.assertEqual(providers.llm_grammar("ollama", "She go to school."), "She goes to school.")
        with mock.patch.object(providers, "_chat_completion", return_value='{"summary": "• Point one\\n• Point two"}'):
            self.assertIn("Point one", providers.llm_summarize("openai_compat", "Long text.", "short", "bullets"))

    def test_llm_synonyms_filters_target_and_multiword(self):
        fake = '{"synonyms": ["Happy", "cheerful", "in high spirits", "glad", "cheerful", "joyful"]}'
        with mock.patch.object(providers, "_chat_completion", return_value=fake):
            out = providers.llm_synonyms("openai_compat", "I am very happy today.", "happy", max_results=5)
        self.assertEqual(out, ["cheerful", "glad", "joyful"])

    def test_openai_compat_requires_api_key(self):
        with mock.patch.dict(os.environ, {"LLM_API_KEY": ""}, clear=False):
            with self.assertRaises(providers.ProviderError):
                providers._chat_completion("openai_compat", "sys", "usr")

    def test_all_8_modes_have_instructions(self):
        for mode in ("standard", "fluency", "formal", "academic", "simple", "creative", "expand", "shorten"):
            self.assertIn(mode, providers.MODE_INSTRUCTIONS)


if __name__ == "__main__":
    unittest.main()
