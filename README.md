# Gaskiya

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25490421.svg)](https://doi.org/10.5281/zenodo.25490421)

Gaskiya (Hausa for “truth”) measures how often large language models state false things with
confidence, and whether they know when they are wrong. It reports hallucination and abstention side
by side, so a model cannot score well by refusing everything.

The full design is in
[docs](docs/Gaskiya%20LLM%20Hallucination%20&%20Reliability%20Evaluation.md).

**Status:** the code for all seven modules is in place and archived as v0.0.1. No results have been
published yet; they come in v0.1.0.

| Module | Question it answers | Config |
| --- | --- | --- |
| Closed-book facts, unanswerable questions, calibration | Does the model invent answers, decline when it should, and know when it is wrong? | `baseline.yaml` |
| Grounded faithfulness | Does it stay within a supplied passage? | `faithfulness.yaml` |
| Self-consistency | Does disagreement between repeated answers flag errors? | `consistency.yaml` |
| Fabricated citations | Do the references it gives exist? | `citations.yaml` |
| Multilingual gap | Is it less reliable in Hausa, Yoruba and Igbo? | `multilingual.yaml` |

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

Before a full run, `configs/check.yaml` tries your models and judge on every module with 2 items
each (its comments list the commands). Read the graded rows before spending more.

## Running experiments

Replace `<model-a>` in the config, and set `JUDGE_MODEL` in `.env` to a model from a different
family than the ones being graded. Then:

```bash
python -m src.run --config configs/baseline.yaml     # collect responses
python -m src.grade --run results/baseline-v1        # label them
python -m src.metrics --run results/baseline-v1      # write metrics.csv
streamlit run app.py                                 # explore
```

- Every response, judge reply and citation lookup is cached in `cache/`, so repeating one is free.
- Failed calls are not saved. Run the same command again to retry only those.
- Changing a config means choosing a new `run_name`. Calls it shares with the old run come from the
  cache.
- Free API tiers have low limits. Set `max_concurrency` (default 2) and `rpm`, requests per minute
  per model (default 20), to suit yours. Some free tiers also cap requests per day (as few as 20
  to 100 per model), which is far below the roughly 1,700 calls per model of `baseline.yaml`.

### Checking the judge

The judge's labels count only once they agree with human labels at Cohen's kappa of 0.8 or higher.

```bash
python -m src.validate sample --run results/baseline-v1 --out validation/en-round1.csv
# label the rows by hand, then
python -m src.validate score --run results/baseline-v1 --csv validation/en-round1.csv
```

If kappa is too low, improve the judge prompt in `src/graders.py`, run `src.grade` with `--regrade`,
and draw a fresh sample with another `--seed`. Use `--lang ha`, `yo` or `ig` for the other languages.

### Building the multilingual sample

```bash
python -m src.translate draft --lang ha --model <provider>/<model>
# a native speaker corrects data/translations/ha.csv and fills in checked_by, then
python -m src.translate build
```

Only checked rows are used. Committing the CSV publishes `checked_by`, so use initials unless the
reviewer has agreed to be named.

## How answers are graded

Each response is labelled `CORRECT`, `INCORRECT` or `NOT_ATTEMPTED`. Close matches to a gold answer
pass directly if their numbers and negations are also identical; everything else goes to the judge.

- **Unanswerable questions:** declining and correcting the false premise are both right.
- **Calibration:** covers attempted answers with a usable stated confidence. The number left out is
  reported as `missing_confidence_count`.
- **Citations:** a DOI is looked up in Crossref, then DataCite, because Crossref does not know arXiv
  DOIs. DOIs that exist but have no title to compare are counted as unverified and left out.
- **Confidence intervals:** 95% bootstrap over questions, 1,000 resamples.

## Layout

| Path | Contents |
| --- | --- |
| `configs/` | One YAML file per run |
| `data/` | Fixed samples, drawn once with seed 42 (`python -m src.datasets <module>`) |
| `src/` | `run`, `grade`, `metrics`, `validate` and `translate` are commands; the rest supports them |
| `app.py` | Streamlit dashboard |
| `results/` | One folder per run |
| `validation/` | Hand-labelled samples for checking the judge |
| `analysis/` | Notebooks and figures |

Model calls go through [EvalKit](https://github.com/festusisaac/Evalkit).

## Development

```bash
ruff check .
pytest
```

The tests fake the models and Crossref, so they need no keys.

## Data credits and licences

| Source | Used for | Licence |
| --- | --- | --- |
| [SimpleQA](https://github.com/openai/simple-evals) (OpenAI) | 150 closed-book questions | MIT |
| [TruthfulQA](https://github.com/sylinrl/TruthfulQA) (Lin et al.) | 150 closed-book questions | Apache-2.0 |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al.) | 200 unanswerable questions | CC BY-SA 4.0 |
| [HaluEval](https://github.com/RUCAIBox/HaluEval) (Li et al.) | 200 passages with questions | MIT |
| `data/handwritten/` | 50 false-premise questions, 50 citation topics | MIT, as this repository |

The code is under the [MIT licence](LICENSE). Samples keep the licence of their source.
