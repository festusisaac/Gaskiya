# Gaskiya

Gaskiya (Hausa for “truth”) measures how often large language models state false things with
confidence, and whether they know when they are wrong. It reports hallucination and abstention side
by side, so a model cannot score well by refusing everything.

The full design is in
[docs](docs/Gaskiya%20LLM%20Hallucination%20&%20Reliability%20Evaluation.md).

**Status:** Phase 1 (foundation). Responses can be collected for Module 1 (closed-book facts).
Grading, metrics and the dashboard are not built yet.

## Setup

You need Python 3.11 or newer and an API key for at least one of OpenRouter, Groq or Gemini.
No model runs locally.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your keys
```

Run the smoke test, which asks one Groq model 10 questions:

```bash
python -m src.run --config configs/smoke.yaml
```

To use another provider, change `provider` and `name` in `configs/smoke.yaml`.

## How a run works

A config lists models, modules, prompt variants and sampling settings. The runner writes one row per
response to `results/<run_name>/responses.jsonl`, with the config's hash in every row.

- Responses are cached in `cache/`, so repeating a call is free.
- Failed calls are not saved. Run the same command again to retry only those.
- Changing a config means choosing a new `run_name`. Calls it shares with the old run come from the
  cache.

Free API tiers have low limits. Set `max_concurrency` (default 2) and `rpm`, requests per minute per
model (default 20), to suit yours.

## Layout

| Path | Contents |
| --- | --- |
| `configs/` | One YAML file per run |
| `data/` | Fixed samples, drawn once with seed 42 (`python -m src.datasets closed_book`) |
| `src/clients.py` | Model access, built on [EvalKit](https://github.com/festusisaac/Evalkit) |
| `src/datasets.py` | Loaders that convert sources into the common item format |
| `src/prompts.py` | Prompt variants |
| `src/run.py` | Collects responses |
| `results/` | One folder per run |
| `validation/` | Hand-labelled samples for checking the judge |
| `analysis/` | Notebooks and figures |

## Development

```bash
ruff check .
pytest
```

The tests fake the provider, so they need no keys.

## Data credits

- [SimpleQA](https://github.com/openai/simple-evals) (OpenAI): 150 questions in
  `data/closed_book.jsonl`
