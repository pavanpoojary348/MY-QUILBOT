"""Stdlib unit tests for MY-QUILBOT v7 dataset/prefix utilities (no torch required)."""

import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import v7_utils  # noqa: E402


class TestV7PipelineUtils(unittest.TestCase):
    def test_all_8_mode_prefixes_present(self):
        expected = {"standard", "fluency", "formal", "academic", "simple", "creative", "expand", "shorten"}
        self.assertEqual(set(v7_utils.MODE_PREFIXES.keys()), expected)
        self.assertEqual(v7_utils.format_prefixed_input("formal", "Hey there."), "formal: Hey there.")
        self.assertEqual(v7_utils.format_prefixed_input("standard", "Hello."), "paraphrase: Hello.")
        self.assertEqual(v7_utils.format_prefixed_input("unknown", "Hello."), "paraphrase: Hello.")

    def test_is_clean_pair_filters_bad_rows(self):
        self.assertFalse(v7_utils.is_clean_pair("Same sentence here.", "same sentence here"))
        self.assertFalse(v7_utils.is_clean_pair("Hi there", "Hello friend"))
        self.assertFalse(v7_utils.is_clean_pair("Check https://example.com now", "Visit this website today"))
        self.assertFalse(v7_utils.is_clean_pair("This is short.", "This is a much much much much much much much longer sentence than before."))
        self.assertTrue(v7_utils.is_clean_pair("The team finished early.", "Our group completed the task ahead of schedule."))

    def test_is_formal_and_academic_pair(self):
        self.assertTrue(v7_utils.is_formal_pair("I can't believe it's gonna rain.", "I cannot believe it is going to rain."))
        self.assertFalse(v7_utils.is_formal_pair("It is raining.", "It's gonna rain!"))
        self.assertTrue(
            v7_utils.is_academic_pair(
                "The new method works better on big data.",
                "The proposed methodology demonstrates superior performance across large-scale datasets.",
            )
        )
        self.assertFalse(
            v7_utils.is_academic_pair(
                "We tested the method.",
                "We evaluated our experimental methodology thoroughly.",
            )
        )

    def test_grouped_split_has_zero_source_leakage(self):
        rows = []
        for i in range(20):
            src = f"Source sentence number {i} for testing."
            rows.append({"mode": "standard", "source": src, "target": f"Standard rewrite {i}."})
            rows.append({"mode": "formal", "source": src.lower(), "target": f"Formal rewrite {i}."})
        splits = v7_utils.grouped_split(rows, val_frac=0.15, test_frac=0.15, seed=7)
        self.assertEqual(sum(len(v) for v in splits.values()), len(rows))
        train_src = {v7_utils.normalize_text(r["source"]) for r in splits["train"]}
        val_src = {v7_utils.normalize_text(r["source"]) for r in splits["validation"]}
        test_src = {v7_utils.normalize_text(r["source"]) for r in splits["test"]}
        self.assertFalse(train_src & val_src)
        self.assertFalse(train_src & test_src)
        self.assertFalse(val_src & test_src)

    def test_write_and_load_model_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = v7_utils.write_model_meta(tmp, base_model="google-t5/t5-small", version=7)
            self.assertTrue(path.is_file())
            meta = v7_utils.load_model_meta(tmp)
            self.assertTrue(meta["mode_prefixes"])
            self.assertEqual(meta["base_model"], "google-t5/t5-small")
            self.assertEqual(meta["version"], 7)


if __name__ == "__main__":
    unittest.main()
