import csv
import json
from pathlib import Path
from statistics import mean

from openai_reference_judge import paired_summary


EVALUATION = Path(__file__).resolve().parent
BENCHMARK = EVALUATION / "results/balanced_50q"
EXPERT_RESULTS = EVALUATION / "results/expert_review"
SCORE_COLUMNS = ("review_id", "question_id", "condition", "score_0_10")
REVIEW_IDS = tuple(f"R{number:03d}" for number in range(1, 101))
CONDITIONS = ("no_rag", "rag")


def question_ids():
    return [row["id"] for row in json.loads(
        (EVALUATION / "benchmarks/retrieval.json").read_text(encoding="utf-8")
    )]


def checked_pairs(records):
    scores = {}
    for question_id, condition, score in records:
        pair = (question_id, condition)
        if pair in scores or isinstance(score, bool) or not 0 <= score <= 1:
            raise ValueError(f"Duplicate pair or invalid normalized score for {pair}")
        scores[pair] = score
    expected_pairs = {(question_id, condition) for question_id in question_ids()
                      for condition in CONDITIONS}
    if scores.keys() != expected_pairs or len(scores) != 100:
        raise ValueError("Expected exactly one score per benchmark question and condition")
    return scores


def expert_scores(rows):
    if sorted(row["review_id"] for row in rows) != list(REVIEW_IDS):
        raise ValueError("Expected each blinded ID R001–R100 exactly once")
    records = [(row["question_id"], row["condition"], int(row["score_0_10"]) / 10)
               for row in rows]
    return checked_pairs(records)


def evaluator_summary(scores):
    identifiers = question_ids()
    no_rag = [scores[question_id, "no_rag"] for question_id in identifiers]
    rag = [scores[question_id, "rag"] for question_id in identifiers]
    paired = paired_summary(no_rag, rag, [False] * len(identifiers))
    return {
        "no_rag_mean": round(mean(no_rag), 4),
        "rag_mean": round(mean(rag), 4),
        **{name: paired[name] for name in (
            "mean_diff", "ci95_low", "ci95_high", "improved_count",
            "unchanged_count", "worsened_count",
        )},
    }


def build_summary():
    with (EXPERT_RESULTS / "scores.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(SCORE_COLUMNS):
            raise ValueError("Unexpected expert score columns")
        expert = expert_scores(list(reader))

    judge_rows = json.loads(
        (BENCHMARK / "judge/all_scores.json").read_text(encoding="utf-8")
    )
    judge = checked_pairs((row["id"], row["source_condition"], row["score"])
                          for row in judge_rows)
    return {
        "methodology": {
            "question_pairs": len(question_ids()),
            "expert_score_divisor": 10,
            "paired_difference": "rag minus no_rag",
            "bootstrap_unit": "question pair",
            "bootstrap_seed": 20261115,
            "bootstrap_resamples": 100000,
            "bootstrap_percentiles": [2.5, 97.5],
            "includes_empty_responses": True,
        },
        "expert": evaluator_summary(expert),
        "gpt-4o-mini": evaluator_summary(judge),
    }


def summary_json():
    return json.dumps(build_summary(), indent=2) + "\n"


if __name__ == "__main__":
    (EXPERT_RESULTS / "summary.json").write_text(summary_json(), encoding="utf-8")
