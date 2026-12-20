"""End-to-end checks with the provider call faked, so they need no keys or network."""

import asyncio
import json
from types import SimpleNamespace

import evalkit.models
import pytest

from src.datasets import load_items, make_item, parse_simpleqa, read_jsonl
from src.grade import grade
from src.metrics import compute
from src.run import load_config, run

CONFIG = """
run_name: {name}
models: [{{provider: groq, name: fake}}]
modules: [closed_book]
prompt_variants: [baseline, permit_abstain]
samples: {samples}
rpm: 60000
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Temporary data/results/cache folders and a fake provider that records its calls."""
    calls = []

    async def fake(model, messages, **kwargs):
        prompt = messages[0]["content"]
        calls.append(prompt)
        if env.broken and "Q1" in prompt:
            raise RuntimeError("boom")
        message = SimpleNamespace(content=f"answer {len(calls)}")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(evalkit.models, "acompletion", fake)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    items = [make_item(f"t-{i}", "closed_book", f"Q{i}?", ["x"], "test") for i in range(3)]
    data = tmp_path / "data"
    data.mkdir()
    (data / "closed_book.jsonl").write_text("\n".join(map(json.dumps, items)), "utf-8")

    def go(name="r", samples=1):
        path = tmp_path / "c.yaml"
        path.write_text(CONFIG.format(name=name, samples=samples), "utf-8")
        return asyncio.run(
            run(load_config(path), tmp_path / "results", data, tmp_path / "cache" / "c.db")
        )

    env = SimpleNamespace(calls=calls, go=go, broken=False, tmp=tmp_path)
    return env


def test_run_writes_one_row_per_call(env):
    out, failures = env.go(samples=2)
    rows = read_jsonl(out)
    assert failures == 0
    assert len(rows) == len(env.calls) == 3 * 2 * 2  # items x variants x samples
    assert len({r["response"] for r in rows}) == 12  # samples are not served from one cache entry
    assert all(r["latency_ms"] >= 0 and r["called_at"] and r["label"] is None for r in rows)


def test_rerun_is_free_and_adds_nothing(env):
    out, _ = env.go()
    before = out.read_text("utf-8")
    env.go()
    assert len(env.calls) == 6
    assert out.read_text("utf-8") == before


def test_cache_is_shared_between_runs(env):
    env.go("a")
    out, _ = env.go("b")
    assert len(env.calls) == 6
    assert len(read_jsonl(out)) == 6


def test_failed_calls_are_retried_on_rerun(env):
    env.broken = True
    out, failures = env.go()
    assert failures == 2
    assert len(read_jsonl(out)) == 4
    env.broken = False
    out, failures = env.go()
    assert failures == 0
    assert len(read_jsonl(out)) == 6


def test_changed_config_needs_a_new_run_name(env):
    env.go(samples=1)
    with pytest.raises(ValueError, match="different config"):
        env.go(samples=2)


def test_missing_key_and_missing_env_var(env, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        env.go()
    path = env.tmp / "j.yaml"
    path.write_text("judge_model: ${NO_SUCH_VAR}", "utf-8")
    with pytest.raises(ValueError, match="NO_SUCH_VAR"):
        load_config(path)


def test_simpleqa_sample_is_reproducible():
    text = "metadata,problem,answer\n" + "\n".join(f"{{}},Q{i}?,A{i}" for i in range(50))
    items = parse_simpleqa(text, 10, seed=1)
    assert items == parse_simpleqa(text, 10, seed=1)
    assert len({i["id"] for i in items}) == 10
    n = int(items[0]["id"].split("-")[1])
    assert items[0]["question"] == f"Q{n}?" and items[0]["gold"] == [f"A{n}"]


def test_committed_sample_is_valid():
    items = load_items("closed_book")
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["question"] and all(i["gold"]) and i["module"] == "closed_book" for i in items)


def test_truncated_empty_reply_is_recorded_and_graded_not_attempted(env, monkeypatch):
    async def cut_off(model, messages, max_tokens, **kwargs):
        env.calls.append(max_tokens)
        message = SimpleNamespace(content="")
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")])

    monkeypatch.setattr(evalkit.models, "acompletion", cut_off)
    out, failures = env.go()
    rows = read_jsonl(out)
    assert failures == 0 and len(rows) == 6 and set(env.calls) == {8192}
    assert {r["finish_reason"] for r in rows} == {"length"}
    env.go()
    assert len(env.calls) == 6  # cached: at temperature 0 it would only happen again

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    asyncio.run(
        grade(
            out.parent,
            "gemini/judge",
            data_dir=env.tmp / "data",
            cache_path=env.tmp / "cache" / "c.db",
        )
    )
    rows = read_jsonl(out)
    assert {(r["label"], r["grader"]) for r in rows} == {("NOT_ATTEMPTED", "truncated")}
    counts = compute(rows).query("metric == 'truncated_count'")["value"]
    assert list(counts) == [3, 3]
