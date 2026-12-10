import argparse
import json
from pathlib import Path
import random

from benchmark_metrics import write_csv
from score_expert_review import BENCHMARK, CONDITIONS, REVIEW_IDS, expert_scores

EMPTY_RESPONSE_DISPLAY = "[No text was generated for this response.]"

def load_outputs():
    inference = BENCHMARK / "inference"
    entries = json.loads((inference / "judge_inputs.json").read_text(encoding="utf-8"))
    outputs = {}
    for entry in entries:
        pair = (entry["id"], entry["condition"])
        trace_path = inference / f"{pair[0]}_{pair[1]}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if pair in outputs or trace["final"] != entry["model_output"]:
            raise ValueError(f"Duplicate or inconsistent saved output for {pair}")
        outputs[pair] = entry["model_output"]
    return outputs


def original_blinding(outputs):
    pairs = [(question_id, condition) for question_id in sorted({pair[0] for pair in outputs})
             for condition in CONDITIONS]
    if set(pairs) != outputs.keys():
        raise ValueError("Saved outputs do not form complete question pairs")
    random.Random(20261115).shuffle(pairs)
    return dict(zip(REVIEW_IDS, pairs, strict=True))


def extract_scores(sheet_rows, outputs):
    blinding = original_blinding(outputs)
    starts = [index for index, (label, _) in enumerate(sheet_rows) if label in blinding]
    ends = starts[1:] + [len(sheet_rows)]
    rows = []
    for start, end in zip(starts, ends):
        review_id, heading = sheet_rows[start]
        question_id, condition = blinding[review_id]
        if heading != f"Question {question_id}":
            raise ValueError(f"{review_id}: question disagrees with the original blinding key")

        block = sheet_rows[start + 1:end]
        answer_starts = [index for index, (label, _) in enumerate(block) if label == "Model answer"]
        score_rows = [index for index, (label, _) in enumerate(block) if label == "Score (0-10)"]
        if len(answer_starts) != 1 or len(score_rows) != 1 or answer_starts[0] >= score_rows[0]:
            raise ValueError(f"{review_id}: expected one model answer and one score")
        answer_rows = block[answer_starts[0]:score_rows[0]]
        if any(label for label, _ in answer_rows[1:]):
            raise ValueError(f"{review_id}: unexpected label in the model answer")
        answer = "\n".join(value or "" for _, value in answer_rows)
        if answer.strip() == EMPTY_RESPONSE_DISPLAY:
            answer = ""
        matches = [candidate for candidate in CONDITIONS
                   if outputs[question_id, candidate].split() == answer.split()]
        if condition not in matches or (len(matches) > 1 and answer.split()):
            raise ValueError(f"{review_id}: missing, ambiguous, or inconsistent answer match")

        score = block[score_rows[0]][1]
        if (type(score) not in (int, float) or not 0 <= score <= 10 or int(score) != score
                or (len(matches) > 1 and score != 0)):
            raise ValueError(f"{review_id}: invalid score or nonzero score for an ambiguous empty answer")
        rows.append({
            "review_id": review_id,
            "question_id": question_id,
            "condition": condition,
            "score_0_10": int(score),
        })
    expert_scores(rows)
    return sorted(rows, key=lambda row: row["review_id"])


def main():
    parser = argparse.ArgumentParser(
        description="Re-extract expert scores with openpyxl and the original blinding shuffle."
    )
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    if args.output_csv.resolve() == args.workbook.resolve():
        parser.error("The output CSV must be separate from the source workbook")

    from openpyxl import load_workbook

    workbook = load_workbook(args.workbook, read_only=True)
    try:
        sheet_rows = list(workbook["Response Review"].iter_rows(max_col=2, values_only=True))
        rows = extract_scores(sheet_rows, load_outputs())
    finally:
        workbook.close()
    write_csv(args.output_csv, rows)


if __name__ == "__main__":
    main()
