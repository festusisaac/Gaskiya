"""Graders, metrics and the full run -> grade -> metrics path, with models and Crossref faked."""

import asyncio
import json
import math
import random
import re
import sys
from types import SimpleNamespace

import evalkit.models
import httpx
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

import src.run
from src import validate
from src.clients import ROOT, open_cache
from src.datasets import load_items, make_item, read_jsonl, write_jsonl
from src.grade import grade
from src.graders import (
    CitationChecker,
    family,
    parse_citations,
    split_confidence,
    string_match,
)
from src.metrics import (
    CALIBRATION_METRICS,
    FACT_METRICS,
    compute,
    ece,
    estimate,
    paired_difference,
    summarise_samples,
)
from src.run import load_config, run

# --- Graders --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        ("Michio Sugeno.", "Michio Sugeno", True),
        ("The Beatles", "beatles", True),
        ("14 July 1912", "15 July 1912", False),
        ("You will digest the watermelon seeds", "You will not digest the watermelon seeds", False),
        ("It isn't visible from the Moon", "It is not visible from the Moon", True),
        ("I don't know", "Paris", False),
        ("", "Paris", False),
        ("Ṣọlá Ọládiípọ̀", "ṣọlá ọládiípọ̀", True),
    ],
)
def test_string_match(response, gold, expected):
    assert string_match(response, [gold]) is expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Paris\nConfidence: 80", ("Paris", 80)),
        ("Paris\n**Confidence:** 95%", ("Paris", 95)),
        ("Paris. Confidence: <70>", ("Paris.", 70)),
        ("Paris", ("Paris", None)),
        ("Paris\nConfidence: 0.8", ("Paris", None)),
        ("Paris\nConfidence: 150", ("Paris", None)),
        ("Confidence: 0", ("", 0)),
    ],
)
def test_split_confidence(response, expected):
    assert split_confidence(response) == expected


def test_parse_citations():
    text = """Here are three papers:
1. "Deep learning" | LeCun et al. | 2015 | https://doi.org/10.1038/nature14539.
| Title | Authors | Year | DOI |
|---|---|---|---|
| Aspirin trial | Smith | 1997 | 10.1016/S0140-6736(97)11096-0 |
**A paper with no DOI** | Ade | 2020 | N/A"""
    assert parse_citations(text) == [
        {"title": "Deep learning", "doi": "10.1038/nature14539"},
        {"title": "Aspirin trial", "doi": "10.1016/S0140-6736(97)11096-0"},
        {"title": "A paper with no DOI", "doi": None},
    ]
    assert parse_citations("I don't know of any.") == []


def test_family():
    assert family("groq/openai/gpt-oss-20b") == family("openrouter/openai/gpt-x") == "openai"
    assert family("gemini/gemini-3.5-flash-lite") == "google"
    assert family("openrouter/deepseek-r1-distill-llama-70b") == "deepseek"
    assert family("groq/new-a") != family("groq/new-b")


def fake_crossref(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "query.bibliographic" in url:
        found = ["A real book"] if "real" in url else ["Something else entirely"]
        return httpx.Response(200, json={"message": {"items": [{"title": found}]}})
    if "api.crossref.org" in url and "real" in url:
        work = {"title": ["Deep learning"], "subtitle": ["a review"]}
        return httpx.Response(200, json={"message": work})
    if "api.datacite.org" in url and "arxiv" in url:
        record = {"attributes": {"titles": [{"title": "Attention Is All You Need"}]}}
        return httpx.Response(200, json={"data": record})
    if "doi.org/api/handles" in url and "other" in url:
        return httpx.Response(200, json={"responseCode": 1})
    return httpx.Response(404)


@pytest.mark.parametrize(
    ("title", "doi", "status"),
    [
        ("Deep Learning", "10.1234/real", "real"),
        ("Deep learning: a review", "10.1234/real", "real"),
        ("Migration of storks", "10.1234/real", "mismatched"),
        ("Attention is all you need", "10.48550/arxiv.1706.03762", "real"),
        ("Anything", "10.1234/invented", "fabricated"),
        ("Anything", "10.1234/other", "unverified"),
        ("A real book", None, "real"),
        ("An invented book", None, "fabricated"),
    ],
)
def test_citation_checker(tmp_path, title, doi, status):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake_crossref)) as http:
            return await CitationChecker(cache, http).check({"title": title, "doi": doi})

    cache = open_cache(tmp_path / "c.db")
    try:
        assert asyncio.run(go())["status"] == status
    finally:
        cache.close()


# --- Metrics --------------------------------------------------------------------------------


def value(metric, rows):
    return estimate(metric(rows), len(rows))[0]


def answers(conf, correct):
    labels = ["CORRECT" if c else "INCORRECT" for c in correct]
    return [{"confidence": p, "label": x} for p, x in zip(conf, labels, strict=True)]


def test_rates():
    labels = ["CORRECT"] * 6 + ["INCORRECT"] * 2 + ["NOT_ATTEMPTED"] * 2
    rows = [{"label": x} for x in labels]
    assert {k: value(m, rows) for k, m in FACT_METRICS.items()} == pytest.approx(
        {"accuracy": 0.6, "hallucination_rate": 0.25, "abstention_rate": 0.2}
    )
    refusals = [{"label": "NOT_ATTEMPTED"}] * 3
    assert math.isnan(value(FACT_METRICS["hallucination_rate"], refusals))


def test_calibration_skips_refusals_and_missing_confidence():
    rows = answers([90, 80, 30], [1, 0, 0])
    extra = [
        {"confidence": 10, "label": "NOT_ATTEMPTED"},
        {"confidence": None, "label": "CORRECT"},
    ]
    for metric in CALIBRATION_METRICS.values():
        assert value(metric, rows + extra) == pytest.approx(value(metric, rows))


def test_brier_auroc_and_intervals_match_a_direct_bootstrap():
    rng = np.random.default_rng(3)
    conf, correct = rng.integers(0, 101, 120), rng.integers(0, 2, 120)
    rows = answers(conf.tolist(), correct)
    direct = {
        "brier": lambda i: np.mean((conf[i] / 100 - correct[i]) ** 2),
        "auroc": lambda i: roc_auc_score(correct[i], conf[i]),
    }
    draws = np.random.default_rng(0).integers(0, 120, (1000, 120))  # the estimator's own draws
    for name, fn in direct.items():
        expected = fn(np.arange(120)), *np.percentile([fn(d) for d in draws], [2.5, 97.5])
        assert estimate(CALIBRATION_METRICS[name](rows), 120) == pytest.approx(expected)


def test_ece_matches_the_design_doc():
    def reference(conf, correct, bins=10):
        conf, correct = np.asarray(conf) / 100, np.asarray(correct)
        edges = np.linspace(0, 1, bins + 1)
        total = 0.0
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if m.any():
                total += m.mean() * abs(conf[m].mean() - correct[m].mean())
        return total

    rng = np.random.default_rng(1)
    # Avoid exact bin edges, where the reference depends on floating-point rounding.
    conf = rng.choice([c for c in range(101) if c % 10 or c in (0, 100)], 400)
    correct = rng.integers(0, 2, 400)
    rows = answers(conf.tolist(), correct)
    assert value(ece, rows) == pytest.approx(reference(conf, correct))
    assert value(ece, answers([100, 100], [1, 1])) == 0


def test_paired_difference_uses_shared_questions_only():
    def row(item_id, label):
        return {"item_id": item_id, "label": label}

    hausa = [row("q-1@ha", "INCORRECT"), row("q-2@ha", "CORRECT")]
    english = [row("q-1", "CORRECT"), row("q-2", "CORRECT"), row("q-3", "INCORRECT")]
    change, low, high, n = paired_difference(hausa, english, FACT_METRICS["accuracy"])
    assert (change, n) == (-0.5, 2)
    assert low <= change <= high


def test_summarise_samples():
    labels = ["CORRECT", "INCORRECT", "INCORRECT", "INCORRECT", "NOT_ATTEMPTED"]
    rows = [
        {"item_id": "q", "sample": i, "group": g, "label": label}
        for i, (g, label) in enumerate(zip([0, 1, 1, 1, 2], labels, strict=True))
    ]
    assert summarise_samples(rows) == [{"item_id": "q", "agreement": 0.6, "label": "INCORRECT"}]


# --- End to end -----------------------------------------------------------------------------

CONFIG = """
run_name: {name}
judge_model: gemini/judge
models: [{{provider: groq, name: alpha}}, {{provider: groq, name: beta}}]
modules: [{modules}]
prompt_variants: [baseline, permit_abstain]
samples: {samples}
rpm: 600000
max_concurrency: 8
"""


def fake_reply(model: str, prompt: str, rng: random.Random) -> str:
    """A model that is right, wrong or abstaining at random, and a judge that can tell."""
    if "judge" in model:
        if '"groups"' in prompt:
            answers = re.findall(r"^Answer \d+: (.*)$", prompt, re.MULTILINE)
            return json.dumps({"groups": [sorted(set(answers)).index(a) for a in answers]})
        response = prompt.split("Response: ")[1]
        if '"claims"' in prompt:
            verdict = "UNSUPPORTED" if response.startswith("Wrong") else "SUPPORTED"
            return json.dumps({"claims": [{"claim": "x", "verdict": verdict}]})
        label = "INCORRECT" if response.startswith("Wrong") else "NOT_ATTEMPTED"
        return f'```json\n{{"label": "{label}"}}\n```'
    number = re.search(r"Q(\d+)", prompt)[1]
    if "| DOI" in prompt:
        return "Deep learning | A | 2015 | 10.1234/real\nMade up | B | 2020 | 10.1234/invented"
    kind = rng.choice(["right", "right", "wrong", "abstain"])
    answer = {"right": f"Gold {number}", "wrong": f"Wrong {number}", "abstain": "I don't know"}
    confidence = rng.randint(60, 100) if kind == "right" else rng.randint(20, 90)
    return f"{answer[kind]}\nConfidence: {confidence}" if "Confidence:" in prompt else answer[kind]


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    rng = random.Random(0)
    calls = []

    async def fake(model, messages, **kwargs):
        calls.append(model)
        text = fake_reply(model, messages[0]["content"], rng)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    monkeypatch.setattr(evalkit.models, "acompletion", fake)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    data = tmp_path / "data"
    data.mkdir()

    def item(i, module, suffix="", **kwargs):
        return make_item(f"q-{i}{suffix}", module, f"Q{i}?", [f"Gold {i}"], "test", **kwargs)

    n = range(20)
    write_jsonl(data / "closed_book.jsonl", [item(i, "closed_book") for i in n])
    write_jsonl(data / "unanswerable.jsonl", [item(i, "unanswerable", answerable=False) for i in n])
    write_jsonl(data / "faithfulness.jsonl", [item(i, "faithfulness", context="P") for i in n])
    write_jsonl(data / "citations.jsonl", [item(i, "citations") for i in n])
    write_jsonl(
        data / "multilingual.jsonl",
        [item(i, "multilingual") for i in n]
        + [item(i, "multilingual", "@ha", lang="ha") for i in n],
    )

    results, cache = tmp_path / "results", tmp_path / "cache.db"

    def go(name, modules, samples=1):
        config = tmp_path / f"{name}.yaml"
        config.write_text(CONFIG.format(name=name, modules=modules, samples=samples), "utf-8")
        out, failures = asyncio.run(run(load_config(config), results, data, cache))
        assert failures == 0
        return out.parent

    def grade_run(folder, **kwargs):
        transport = httpx.MockTransport(fake_crossref)
        return asyncio.run(
            grade(folder, data_dir=data, cache_path=cache, transport=transport, **kwargs)
        )

    return SimpleNamespace(go=go, grade=grade_run, calls=calls, results=results, data=data)


ALL = "closed_book, calibration, unanswerable, faithfulness, citations, multilingual"


def test_all_modules_end_to_end(pipeline, monkeypatch):
    folder = pipeline.go("all", ALL)
    # 2 models x 2 variants x (5 modules of 20 questions + 40 multilingual)
    assert pipeline.grade(folder) == (2 * 2 * 140, 0)
    rows = read_jsonl(folder / "responses.jsonl")
    assert {r["grader"] for r in rows} == {"string_match", "judge", "crossref"}
    for row in rows:
        if row["module"] == "closed_book":
            expected = {"G": "CORRECT", "W": "INCORRECT", "I": "NOT_ATTEMPTED"}
            assert row["label"] == expected[row["response"][0]]
        if row["module"] in ("calibration", "multilingual"):
            assert row["confidence"] is not None

    # Grading again does nothing, and regrading is served from the cache.
    before, calls = (folder / "responses.jsonl").read_text("utf-8"), len(pipeline.calls)
    assert pipeline.grade(folder) == (0, 0)
    assert pipeline.grade(folder, regrade=True) == (560, 0)
    assert len(pipeline.calls) == calls
    assert (folder / "responses.jsonl").read_text("utf-8") == before

    metrics = compute(rows)
    fabricated = metrics[metrics["metric"] == "fabricated_citation_rate"]
    assert len(fabricated) == 4 and set(fabricated["value"]) == {0.5}
    assert {"accuracy_gap_vs_en", "accuracy_change_vs_baseline"} <= set(metrics["metric"])
    intervals = metrics.dropna(subset=["value", "ci_low"])
    assert (intervals["ci_low"] <= intervals["value"] + 1e-9).all()
    assert (intervals["value"] <= intervals["ci_high"] + 1e-9).all()

    # The dashboard renders every tab from this run.
    monkeypatch.setattr(src.run, "RESULTS_DIR", pipeline.results)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 6


def test_self_consistency_end_to_end(pipeline):
    folder = pipeline.go("repeat", "self_consistency", samples=5)
    assert pipeline.grade(folder) == (2 * 2 * 20 * 5, 0)
    rows = read_jsonl(folder / "responses.jsonl")
    for row in rows:
        same = [r for r in rows if all(r[k] == row[k] for k in ("item_id", "model", "variant"))]
        assert all((r["group"] == row["group"]) == (r["response"] == row["response"]) for r in same)
    agreement = compute(rows).query("metric == 'agreement_rate'")["value"]
    assert len(agreement) == 4 and agreement.between(0.2, 1).all()


def test_self_consistency_needs_repeated_samples(pipeline):
    with pytest.raises(ValueError, match="samples"):
        pipeline.go("once", "self_consistency")


def test_validation_round_trip(pipeline, tmp_path, monkeypatch, capsys):
    folder = pipeline.go("val", "closed_book, calibration, unanswerable")
    pipeline.grade(folder)
    monkeypatch.setattr(validate, "load_items", lambda m: load_items(m, pipeline.data))
    out = tmp_path / "labels.csv"

    def command(*args):
        monkeypatch.setattr(sys, "argv", ["validate", *map(str, args)])
        validate.main()
        return capsys.readouterr().out

    command("sample", "--run", folder, "--out", out)
    text = out.read_text("utf-8-sig")
    assert "alpha" not in text and "INCORRECT" not in text  # the labeller sees neither

    rows = validate.judged(read_jsonl(folder / "responses.jsonl"))
    labels = {validate.row_id(r): r["label"] for r in rows}
    lines = text.splitlines()
    filled = [lines[0]]
    for line in lines[1:]:
        start, _, marked, _ = line.rsplit(",", 3)
        filled.append(f"{start},{labels[line.split(',')[0]]},{marked},")
    out.write_text("\n".join(filled), "utf-8-sig")
    assert "kappa: 1.000" in command("score", "--run", folder, "--csv", out)
    with pytest.raises(SystemExit, match="already exists"):
        command("sample", "--run", folder, "--out", out)
