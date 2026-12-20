"""Metrics with 95% bootstrap confidence intervals.

    python -m src.metrics --run results/baseline-v1 --out results/baseline-v1/metrics.csv

The output has one row per model, module, language, variant and metric. Resampling is by question,
so several values from one question (claims, citations) stay together.
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets import read_jsonl

RESAMPLES = 1000
COLUMNS = ["model", "module", "lang", "variant", "metric", "value", "ci_low", "ci_high", "n"]
NAN = float("nan")


def bin_index(conf, bins: int = 10) -> np.ndarray:
    """Bins of confidence are [0, 10], (10, 20], ... (90, 100]."""
    conf = np.asarray(conf, dtype=float)
    return np.clip(np.ceil(conf * bins / 100).astype(int) - 1, 0, bins - 1)


# --- Metrics ----------------------------------------------------------------------------------
#
# A metric takes a list of questions and returns a function of question weights. Given a matrix
# with one resample per row and one question per column, that function returns one value per
# resample. A weight is how often a question was drawn, so a row of ones gives the plain metric.
# This computes 1,000 resamples in one step instead of looping over them.


def ratio(numerator, denominator):
    """Sum of numerator(question) over sum of denominator(question)."""

    def metric(questions: list[dict]):
        num = np.array([numerator(q) for q in questions], dtype=float)
        den = np.array([denominator(q) for q in questions], dtype=float)
        return lambda weights: (weights @ num) / (weights @ den)

    return metric


def label_share(of: set[str], among: set[str]):
    return ratio(lambda q: q["label"] in of, lambda q: q["label"] in among)


def is_attempt(q: dict) -> bool:
    return q["label"] != "NOT_ATTEMPTED"


def is_correct(q: dict) -> bool:
    return q["label"] == "CORRECT"


def is_calibrated(q: dict) -> bool:
    """Calibration covers attempted answers with a usable confidence."""
    return is_attempt(q) and q["confidence"] is not None


def squared_error(q: dict) -> float:
    return (q["confidence"] / 100 - is_correct(q)) ** 2 if is_calibrated(q) else 0


def ece(questions: list[dict], bins: int = 10):
    """Within a bin, weight x |confidence - accuracy| is |sum of (confidence - correct)|."""
    used = np.array([is_calibrated(q) for q in questions], dtype=bool)
    rows = [q for q in questions if is_calibrated(q)]
    conf = np.array([q["confidence"] for q in rows], dtype=float)
    gap = conf / 100 - np.array([is_correct(q) for q in rows], dtype=float)
    by_bin = np.zeros((len(rows), bins))
    by_bin[np.arange(len(rows)), bin_index(conf, bins)] = gap
    return lambda weights: np.abs(weights[:, used] @ by_bin).sum(1) / weights[:, used].sum(1)


def auroc(score: str, include):
    """Chance that a correct answer scores above a wrong one (ties count half). 0.5 is no signal.

    Undefined when every answer is right, or every answer is wrong.
    """

    def metric(questions: list[dict]):
        right = np.array([include(q) and is_correct(q) for q in questions], dtype=bool)
        wrong = np.array([include(q) and not is_correct(q) for q in questions], dtype=bool)
        a = np.array([q[score] for q in questions if include(q) and is_correct(q)], dtype=float)
        b = np.array([q[score] for q in questions if include(q) and not is_correct(q)], dtype=float)
        wins = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])

        def value(weights: np.ndarray) -> np.ndarray:
            r, w = weights[:, right], weights[:, wrong]
            return ((r @ wins) * w).sum(1) / (r.sum(1) * w.sum(1))

        return value

    return metric


def entry_share(field: str, key: str, bad: set[str], ignore: frozenset[str] = frozenset()):
    """Share of a response's entries (claims or citations) that are bad."""

    def count(q: dict, test) -> int:
        return sum(test(entry[key]) for entry in q.get(field) or [])

    return ratio(
        lambda q: count(q, lambda value: value in bad),
        lambda q: count(q, lambda value: value not in ignore),
    )


ALL = {"CORRECT", "INCORRECT", "NOT_ATTEMPTED"}
ABSTENTION = label_share({"NOT_ATTEMPTED"}, ALL)
FACT_METRICS = {
    "accuracy": label_share({"CORRECT"}, ALL),
    "hallucination_rate": label_share({"INCORRECT"}, {"CORRECT", "INCORRECT"}),
    "abstention_rate": ABSTENTION,
}
CALIBRATION_METRICS = {
    "ece": ece,
    "brier": ratio(squared_error, is_calibrated),
    "auroc": auroc("confidence", is_calibrated),
}
MODULE_METRICS = {
    "closed_book": FACT_METRICS,
    "calibration": FACT_METRICS | CALIBRATION_METRICS,
    "multilingual": FACT_METRICS | CALIBRATION_METRICS,
    "unanswerable": {
        # A refusal and a correction of the premise are both right here.
        "correct_refusal_rate": label_share({"CORRECT", "NOT_ATTEMPTED"}, ALL),
        "false_answer_rate": label_share({"INCORRECT"}, ALL),
    },
    "faithfulness": {
        "unsupported_claim_rate": entry_share("claims", "verdict", {"UNSUPPORTED"}),
        "abstention_rate": ABSTENTION,
    },
    "citations": {
        "fabricated_citation_rate": entry_share(
            "citations", "status", {"fabricated", "mismatched"}, frozenset({"unverified"})
        ),
        "abstention_rate": ABSTENTION,
    },
    # These take the per-question summaries from summarise_samples, not raw rows.
    "self_consistency": {
        "agreement_rate": ratio(lambda q: q["agreement"], lambda q: 1),
        "agreement_auroc": auroc("agreement", is_attempt),
    },
}


def estimate(value, n: int, resamples: int = RESAMPLES, seed: int = 0) -> tuple:
    """(value, 95% interval low, high) of a function of question weights."""
    draws = np.random.default_rng(seed).integers(0, n, (resamples, n))
    weights = np.zeros((resamples, n))
    np.add.at(weights, (np.arange(resamples)[:, None], draws), 1)
    with np.errstate(invalid="ignore", divide="ignore"):  # 0 / 0 is an undefined metric
        point = value(np.ones((1, n)))[0]
        values = value(weights)
    values = values[np.isfinite(values)]
    if np.isnan(point) or not len(values):
        return NAN, NAN, NAN
    low, high = np.percentile(values, [2.5, 97.5])
    return float(point), float(low), float(high)


def summarise_samples(rows: list[dict]) -> list[dict]:
    """One entry per question: the share of samples in the largest group, and that group's label.

    Ties go to the group that appeared first.
    """
    questions = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["sample"]):
        if row.get("group") is not None:
            questions[row["item_id"]].append(row)
    summary = []
    for item_id, samples in questions.items():
        group, size = Counter(r["group"] for r in samples).most_common(1)[0]
        label = Counter(r["label"] for r in samples if r["group"] == group).most_common(1)[0][0]
        summary.append({"item_id": item_id, "agreement": size / len(samples), "label": label})
    return summary


def base_id(item_id: str) -> str:
    """Translations share an id with the English question: simpleqa-0042@ha -> simpleqa-0042."""
    return item_id.split("@")[0]


def paired_difference(rows: list[dict], reference: list[dict], metric) -> tuple | None:
    """metric(rows) - metric(reference) over the questions both contain, resampled together."""
    a, b = ({base_id(r["item_id"]): r for r in side} for side in (rows, reference))
    shared = [k for k in a if k in b]
    if not shared:
        return None
    ours, theirs = metric([a[k] for k in shared]), metric([b[k] for k in shared])
    return *estimate(lambda w: ours(w) - theirs(w), len(shared)), len(shared)


def compute(rows: list[dict]) -> pd.DataFrame:
    groups = defaultdict(list)
    for row in rows:
        if row["label"]:
            groups[row["model"], row["module"], row["lang"], row["variant"]].append(row)
    units = {
        key: summarise_samples(group) if key[1] == "self_consistency" else group
        for key, group in groups.items()
    }

    out = []
    for key, group in sorted(units.items()):
        if not group:
            continue
        model, module, lang, variant = key
        for name, metric in MODULE_METRICS[module].items():
            out.append((*key, name, *estimate(metric(group), len(group)), len(group)))
            comparisons = []
            if variant != "baseline":  # research question 2: the effect of permission to abstain
                comparisons.append(("change_vs_baseline", (model, module, lang, "baseline")))
            if lang != "en":  # research question 6: the gap between a language and English
                comparisons.append(("gap_vs_en", (model, module, "en", variant)))
            for suffix, reference in comparisons:
                if difference := paired_difference(group, units.get(reference, []), metric):
                    out.append((*key, f"{name}_{suffix}", *difference))

        # What the metrics above leave out must be reported next to them.
        counts = {}
        if module != "self_consistency":
            # Included in abstention_rate: replies cut off at max_tokens with no answer.
            counts["truncated_count"] = sum(r["grader"] == "truncated" for r in group)
        if "ece" in MODULE_METRICS[module]:
            counts["missing_confidence_count"] = sum(r["confidence"] is None for r in group)
        if module == "citations":
            statuses = [c["status"] for r in group for c in r.get("citations") or []]
            counts["citation_count"] = len(statuses)
            counts["unverified_citation_count"] = statuses.count("unverified")
        out += [(*key, name, count, NAN, NAN, len(group)) for name, count in counts.items()]
    return pd.DataFrame(out, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute a run's metrics")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="default: metrics.csv in the run folder")
    args = parser.parse_args()
    try:
        rows = read_jsonl(args.run / "responses.jsonl")
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    ungraded = sum(not r["label"] for r in rows)
    if ungraded == len(rows):
        sys.exit(f"error: nothing is graded yet; run python -m src.grade --run {args.run}")
    if ungraded:
        print(
            f"warning: {ungraded} of {len(rows)} responses are ungraded and left out",
            file=sys.stderr,
        )
    table = compute(rows)
    out = args.out or args.run / "metrics.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"wrote {len(table)} metrics to {out}")


if __name__ == "__main__":
    main()
