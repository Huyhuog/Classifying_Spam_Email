import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from src.training import TrainingRun, measure_prediction


def config(model="logistic_regression"):
    return {
        "model": model, "parameters": {"learning_rate": 0.01}, "seed": 42,
        "features": {"type": "tfidf"}, "data": {"version": "synthetic-test"},
    }


class TrainingTests(unittest.TestCase):
    def test_history_validation_and_runs_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            with TrainingRun(config(), directory) as run:
                run.log_epoch(1, 0.7)
                run.log_epoch(2, 0.5, 0.8)
                run.record_validation([0, 0, 1, 1], [0, 1, 1, 1])
            with TrainingRun(config("naive_bayes"), directory) as other:
                other.record_validation([0, 1], [0, 1])
            summary = json.loads((run.directory / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["validation"]["confusion_matrix"], [[1, 1], [0, 2]])
            self.assertAlmostEqual(summary["validation"]["f1_spam"], 0.8)
            with (run.directory / "history.csv").open(newline="") as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([row["epoch"] for row in history], ["1", "2"])
            self.assertEqual(history[0]["validation_f1"], "")
            self.assertNotEqual(run.directory, other.directory)
            self.assertFalse((other.directory / "history.csv").exists())
            self.assertTrue((run.directory / "environment.json").is_file())
            self.assertEqual(json.loads((run.directory / "config.json").read_text()), config())

    def test_failure_keeps_partial_history_and_reraises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with TrainingRun(config(), directory) as run:
                    run.log_epoch(1, 0.7)
                    raise RuntimeError("synthetic failure")
            summary = json.loads((run.directory / "summary.json").read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["error_type"], "RuntimeError")
            self.assertIn("synthetic failure", (run.directory / "training.log").read_text())
            self.assertTrue((run.directory / "history.csv").is_file())

    def test_rejects_invalid_history_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            with TrainingRun(config(), directory) as run:
                for loss in [float("nan"), float("inf"), -1]:
                    with self.assertRaises(ValueError):
                        run.log_epoch(1, loss)
                run.log_epoch(1, 0.5)
                with self.assertRaises(ValueError):
                    run.log_epoch(1, 0.4)
                with self.assertRaises(ValueError):
                    run.record_validation([0, 1], [0, 2])
            with self.assertRaises(ValueError):
                TrainingRun({"model": "../invalid"}, directory)

    def test_sparse_batch_timing_excludes_warmup_and_reports_units(self):
        inputs = csr_matrix(np.eye(2))
        calls = []

        def predict(values):
            calls.append(values)
            return np.array([0, 1])

        with patch("src.training.time.perf_counter", side_effect=[1, 1.004, 2, 2.002, 3, 3.006]):
            predictions, timing = measure_prediction(predict, inputs, repeats=3)
        np.testing.assert_array_equal(predictions, [0, 1])
        self.assertEqual(len(calls), 4)
        self.assertEqual(timing["batch_size"], 2)
        self.assertAlmostEqual(timing["median_batch_s"], 0.004)
        self.assertAlmostEqual(timing["amortized_per_email_ms"], 2)
        with self.assertRaises(ValueError):
            measure_prediction(predict, inputs[:0])


if __name__ == "__main__":
    unittest.main()
