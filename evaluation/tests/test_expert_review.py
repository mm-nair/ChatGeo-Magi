import csv
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_metrics import bootstrap
from import_expert_review import EMPTY_RESPONSE_DISPLAY, extract_scores, load_outputs
from score_expert_review import (
    EXPERT_RESULTS,
    REVIEW_IDS,
    evaluator_summary,
    expert_scores,
    summary_json,
)


class ExpertReviewTests(unittest.TestCase):
    def setUp(self):
        with (EXPERT_RESULTS / "scores.csv").open(newline="", encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))

    def test_complete_dataset(self):
        scores = expert_scores(self.rows)
        self.assertEqual(len(scores), 100)
        self.assertEqual(len({question_id for question_id, _ in scores}), 50)
        self.assertEqual({row["review_id"] for row in self.rows}, set(REVIEW_IDS))
        self.assertEqual(expert_scores(self.rows)[self.rows[0]["question_id"],
                                                  self.rows[0]["condition"]],
                         int(self.rows[0]["score_0_10"]) / 10)
        self.assertEqual(
            evaluator_summary(scores)["mean_diff"],
            round(sum(scores[question_id, "rag"] - score
                      for (question_id, condition), score in scores.items()
                      if condition == "no_rag") / 50, 4),
        )
        with self.assertRaises(ValueError):
            expert_scores(self.rows[:-1])

    def test_blinded_mapping_and_multiline_answers(self):
        outputs = load_outputs()
        sheet_rows = []
        for row in reversed(self.rows):
            question_id = row["question_id"]
            answer = outputs[question_id, row["condition"]].strip()
            first, _, second = answer.partition("\n")
            sheet_rows.extend([
                (row["review_id"], f"Question {question_id}"),
                ("Model answer", first if answer else EMPTY_RESPONSE_DISPLAY),
                (None, second),
                ("Score (0-10)", int(row["score_0_10"])),
            ])
        self.assertEqual(extract_scores(sheet_rows, outputs),
                         [{**row, "score_0_10": int(row["score_0_10"])} for row in self.rows])

        sheet_rows[1] = ("Model answer", "Unexpected workbook text")
        with self.assertRaisesRegex(ValueError, "answer match"):
            extract_scores(sheet_rows, outputs)

    def test_q31_empty_scores_are_interchangeable(self):
        q31 = [row for row in self.rows if row["question_id"] == "Q31"]
        self.assertEqual(
            [(row["review_id"], row["condition"], row["score_0_10"]) for row in q31],
            [("R003", "rag", "0"), ("R098", "no_rag", "0")],
        )
        outputs = load_outputs()
        self.assertTrue(all(not outputs["Q31", row["condition"]].strip() for row in q31))

    def test_seeded_bootstrap(self):
        differences = [-0.25, 0.0, 0.125, 0.375]
        expected = [-0.15625, 0.28125]
        for _ in range(2):
            self.assertEqual(bootstrap(
                differences, seed=20261115, resamples=100000
            ), expected)

    def test_saved_summary_reproduces_exactly(self):
        self.assertEqual(summary_json().encode(), (EXPERT_RESULTS / "summary.json").read_bytes())
