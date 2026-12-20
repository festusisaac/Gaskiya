"""Check the LLM judge against human labels.

    python -m src.validate sample --run results/baseline-v1 --out validation/en-round1.csv
    # fill in human_label by hand (and second_label on the rows marked for it), then
    python -m src.validate score --run results/baseline-v1 --csv validation/en-round1.csv

The CSV hides the judge's labels and the model names. Only judge-graded rows are sampled.
"""

import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.datasets import load_items, read_jsonl
from src.graders import LABELS, split_confidence
from src.prompts import CONFIDENCE_MODULES
from src.run import row_key

SAMPLE_SIZE = 100
MIN_PER_LABEL = 20
SECOND_LABELLER = 30
TARGET_KAPPA = 0.8
# Faithfulness is judged per claim and citations are checked by lookup, so neither fits here.
MODULES = {"closed_book", "calibration", "unanswerable", "self_consistency", "multilingual"}
FIELDS = [
    "row_id",
    "module",
    "question",
    "context",
    "gold",
    "response",
    "human_label",
    "needs_second_label",
    "second_label",
]


def row_id(row: dict) -> str:
    return hashlib.sha256(repr(row_key(row)).encode()).hexdigest()[:12]


def judged(rows: list[dict], lang: str | None = None) -> list[dict]:
    return [
        r
        for r in rows
        if r["grader"] == "judge" and r["module"] in MODULES and lang in (None, r["lang"])
    ]


def stratified(rows: list[dict], seed: int) -> list[dict]:
    """100 rows with at least 20 per label, as far as the run has them, in random order."""
    rng = random.Random(seed)
    pool = rng.sample(rows, len(rows))
    picked, rest = [], []
    taken = dict.fromkeys(LABELS, 0)
    for row in pool:
        reserved = taken[row["label"]] < MIN_PER_LABEL
        taken[row["label"]] += reserved
        (picked if reserved else rest).append(row)
    picked += rest[: SAMPLE_SIZE - len(picked)]
    return rng.sample(picked, len(picked))


def write_sample(rows: list[dict], out: Path) -> None:
    items = {(m, i["id"]): i for m in {r["module"] for r in rows} for i in load_items(m)}
    out.parent.mkdir(parents=True, exist_ok=True)
    # The BOM makes Excel read Hausa, Yoruba and Igbo letters correctly. Mode "x" refuses to
    # overwrite a file that may already hold labels.
    with open(out, "x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for n, row in enumerate(rows):
            item = items[row["module"], row["item_id"]]
            response = row["response"]
            if row["module"] in CONFIDENCE_MODULES:
                response = split_confidence(response)[0]
            writer.writerow(
                {
                    "row_id": row_id(row),
                    "module": row["module"],
                    "question": item["question"],
                    "context": item["context"] or "",
                    "gold": "; ".join(item["gold"]) or "(the passage does not answer this)",
                    "response": response,
                    "needs_second_label": "yes" if n < SECOND_LABELLER else "",
                }
            )


def read_labels(path: Path, column: str) -> dict[str, str]:
    labels = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if label := (row[column] or "").strip().upper():
                if label not in LABELS:
                    raise ValueError(f"{path}: '{label}' is not a valid {column} ({row['row_id']})")
                labels[row["row_id"]] = label
    return labels


def sample_command(args) -> None:
    picked = stratified(judged(read_jsonl(args.run / "responses.jsonl"), args.lang), args.seed)
    if not picked:
        raise ValueError(f"no judge-graded '{args.lang}' responses in {args.run}")
    write_sample(picked, args.out)
    print(f"wrote {len(picked)} responses to {args.out}")
    print(f"fill in human_label with one of: {', '.join(LABELS)}")
    for label in LABELS:
        if (count := sum(r["label"] == label for r in picked)) < MIN_PER_LABEL:
            print(f"warning: the run has only {count} {label} responses", file=sys.stderr)


def score_command(args) -> None:
    human = read_labels(args.csv, "human_label")
    second = read_labels(args.csv, "second_label")
    machine = {row_id(r): r["label"] for r in judged(read_jsonl(args.run / "responses.jsonl"))}
    ids = [i for i in human if i in machine]
    if not ids:
        raise ValueError(f"no labelled rows in {args.csv} match {args.run}")
    if len(ids) < len(human):
        print(f"warning: {len(human) - len(ids)} rows are not in this run", file=sys.stderr)

    by_human, by_judge = [human[i] for i in ids], [machine[i] for i in ids]
    kappa = cohen_kappa_score(by_human, by_judge)
    verdict = "meets" if kappa >= TARGET_KAPPA else "does not meet"
    print(f"judge vs human kappa: {kappa:.3f} on {len(ids)} responses")
    print(f"this {verdict} the {TARGET_KAPPA} target")
    print("\nconfusion matrix (rows: human, columns: judge)")
    print(" " * 14 + "".join(f"{label:>15}" for label in LABELS))
    matrix = confusion_matrix(by_human, by_judge, labels=LABELS)
    for label, counts in zip(LABELS, matrix, strict=True):
        print(f"{label:<14}" + "".join(f"{c:>15}" for c in counts))
    if both := [i for i in second if i in human]:
        agreement = cohen_kappa_score([human[i] for i in both], [second[i] for i in both])
        print(f"\nhuman vs human kappa: {agreement:.3f} on {len(both)} responses")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the judge against human labels")
    commands = parser.add_subparsers(required=True)
    sample = commands.add_parser("sample", help="export responses to label by hand")
    sample.add_argument("--run", type=Path, required=True)
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--lang", default="en", help="validate each language separately")
    sample.add_argument("--seed", type=int, default=42, help="change it to draw a fresh sample")
    sample.set_defaults(command=sample_command)
    score = commands.add_parser("score", help="compare the judge with the human labels")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--csv", type=Path, required=True)
    score.set_defaults(command=score_command)
    args = parser.parse_args()
    try:
        args.command(args)
    except FileExistsError:
        sys.exit(f"error: {args.out} already exists and may hold labels; choose another name")
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
