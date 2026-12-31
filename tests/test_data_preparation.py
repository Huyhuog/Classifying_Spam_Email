import itertools
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data import content_keys, load_dataset, prepare_email_data
from src.eda import plot_eda, text_features, token_frequencies
from src.split import split_data
from src.preprocessing import clean_text, cross_duplicates, preprocess


def sample_sources():
    old = pd.DataFrame({"text": [f"old message {i}" for i in range(40)], "spam": [0, 1] * 20})
    new = pd.DataFrame({
        "text": [f"new subject: offer ${i}!" for i in range(40)],
        "label_num": [0, 1] * 20, "label": ["ham", "spam"] * 20,
    })
    return old, new


class PreparationTests(unittest.TestCase):
    def test_content_keys_match_preprocessing_and_preserve_index(self):
        texts = pd.Series([
            " Subject: <b>HELLO &amp; world!</b>",
            "hello world",
            "Subject: &lt;b&gt;Offer $10!&lt;/b&gt;",
        ], index=[4, 8, 12])
        original = texts.copy()
        pd.testing.assert_series_equal(content_keys(texts), texts.map(clean_text))
        self.assertEqual(content_keys(texts).tolist(), ["hello world", "hello world", "offer 10"])
        pd.testing.assert_series_equal(texts, original)

    def test_cleaning_equivalent_duplicates_removed_before_split(self):
        old, new = sample_sources()
        old.loc[0, "text"] = "Subject: <b>HELLO &amp; world!</b>"
        new.loc[0, "text"] = "hello world"
        data, audit = prepare_email_data(old, new)
        self.assertEqual(audit["duplicate_rows_removed"], 1)
        cleaned = {name: preprocess(part) for name, part in split_data(data).items()}
        self.assertFalse(any(cross_duplicates(cleaned).values()))

    def test_load_checks_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("text,spam\nhello,0\n", encoding="utf-8")
            self.assertEqual(load_dataset(path).iloc[0].to_dict(), {"text": "hello", "spam": 0})
            path.write_text("text\nhello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "spam"):
                load_dataset(path)

    def test_deduplicates_across_sources_without_changing_text_or_inputs(self):
        old, new = sample_sources()
        old.loc[0, "text"] = "  Hello\nWORLD  "
        new.loc[0, "text"] = "hello world"
        originals = old.copy(deep=True), new.copy(deep=True)
        data, audit = prepare_email_data(old, new)
        self.assertEqual(len(data), 79)
        self.assertEqual(data.iloc[0]["text"], "  Hello\nWORLD  ")
        self.assertEqual(audit["cross_source_shared_contents"], 1)
        self.assertEqual(audit["duplicate_rows_removed"], 1)
        pd.testing.assert_frame_equal(old, originals[0])
        pd.testing.assert_frame_equal(new, originals[1])

    def test_conflicting_content_removes_entire_group(self):
        old, new = sample_sources()
        new.loc[1, "text"] = old.loc[0, "text"].upper()
        data, audit = prepare_email_data(old, new)
        self.assertEqual(audit["conflicting_groups"], 1)
        self.assertEqual(audit["conflict_rows_removed"], 2)
        self.assertNotIn("old message 0", content_keys(data["text"]).tolist())

    def test_invalid_text_labels_and_label_mismatch_are_counted(self):
        old, new = sample_sources()
        old.loc[0, "text"] = None
        old.loc[1, "text"] = " \n "
        old.loc[2, "text"] = 123
        old.loc[3, "spam"] = 2
        old["spam"] = old["spam"].astype(float)
        old.loc[4, "spam"] = 0.5
        new.loc[0, "label"] = "spam"
        data, audit = prepare_email_data(old, new)
        self.assertEqual(audit["invalid_rows"], 6)
        self.assertEqual(audit["sources"][0]["invalid_text"], 3)
        self.assertEqual(audit["sources"][0]["invalid_label"], 2)
        self.assertEqual(audit["sources"][1]["label_mismatch"], 1)
        self.assertTrue(data["spam"].isin([0, 1]).all())

    def test_empty_input_and_missing_new_schema(self):
        old, new = sample_sources()
        with self.assertRaisesRegex(ValueError, "No valid"):
            prepare_email_data(old.iloc[:0], new.iloc[:0])
        with self.assertRaisesRegex(ValueError, "label"):
            prepare_email_data(old, new.drop(columns="label"))

    def test_split_is_reproducible_complete_and_disjoint(self):
        data, _ = prepare_email_data(*sample_sources())
        original = data.copy(deep=True)
        first, second = split_data(data), split_data(data)
        self.assertEqual([len(first[name]) for name in first], [56, 12, 12])
        for name, part in first.items():
            pd.testing.assert_frame_equal(part, second[name])
            self.assertEqual(set(part["spam"]), {0, 1})
        for left, right in itertools.combinations(first.values(), 2):
            self.assertFalse(set(left["record_id"]) & set(right["record_id"]))
            self.assertFalse(set(content_keys(left["text"])) & set(content_keys(right["text"])))
        self.assertEqual(set(pd.concat(first.values())["record_id"]), set(data["record_id"]))
        pd.testing.assert_frame_equal(data, original)

    def test_split_rejects_duplicate_content(self):
        data, _ = prepare_email_data(*sample_sources())
        data.loc[1, "text"] = data.loc[0, "text"].upper()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            split_data(data)


class EdaTests(unittest.TestCase):
    def test_normalization_precedes_stopword_filtering(self):
        train = pd.DataFrame({"text": ["the, and. Business business!", "the, AND.", ""], "spam": [1, 0, 0]})
        counts = token_frequencies(train)
        self.assertEqual(counts["token"].tolist(), ["business"])
        self.assertEqual(counts.iloc[0]["count"], 2)
        self.assertEqual(counts.iloc[0]["per_1000_tokens"], 1000)

    def test_all_five_figures_render_and_do_not_mutate_train(self):
        data, _ = prepare_email_data(*sample_sources())
        original = data.copy(deep=True)
        features = text_features(data)
        self.assertTrue(features.loc[data["source"].eq("spam_ham_dataset.csv"), "!"].all())
        figures = plot_eda(data)
        self.assertEqual(set(figures), {"label_distribution", "length_distribution", "top_tokens", "source_distribution", "text_signals"})
        with tempfile.TemporaryDirectory() as directory:
            for name, figure in figures.items():
                path = Path(directory) / f"{name}.png"
                figure.savefig(path)
                self.assertGreater(path.stat().st_size, 0)
                plt.close(figure)
        pd.testing.assert_frame_equal(data, original)

    def test_empty_token_vocabulary_still_plots(self):
        train = pd.DataFrame({"text": ["the and", "and the"], "spam": [0, 1], "source": ["a", "b"]})
        self.assertTrue(token_frequencies(train).empty)
        for figure in plot_eda(train).values():
            figure.canvas.draw()
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
