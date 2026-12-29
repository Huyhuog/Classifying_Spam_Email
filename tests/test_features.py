import unittest

import pandas as pd

from src.features import build_features


class FeatureTests(unittest.TestCase):
    def test_fit_on_train_only(self):
        splits = {
            "train": pd.DataFrame({"clean_text": ["free prize", "project meeting"]}),
            "validation": pd.DataFrame({"clean_text": ["free lottery"]}),
            "test": pd.DataFrame({"clean_text": ["holiday"]}),
        }
        vectorizer, matrices = build_features(splits)
        self.assertNotIn("lottery", vectorizer.vocabulary_)
        self.assertNotIn("holiday", vectorizer.vocabulary_)
        columns = {matrix.shape[1] for matrix in matrices.values()}
        self.assertEqual(columns, {len(vectorizer.vocabulary_)})


if __name__ == "__main__":
    unittest.main()
