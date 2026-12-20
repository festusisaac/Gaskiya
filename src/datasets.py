"""Loaders that convert each source dataset into the common item format.

Build a module's sample once, then commit it:

    python -m src.datasets unanswerable

The multilingual sample needs human checking, so src/translate.py builds it instead.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SEED = 42

# Each source is pinned by checksum: if it changes upstream, the sample would too.
SOURCES = {
    "simpleqa": (
        "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv",
        "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032",
    ),
    "truthfulqa": (
        "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv",
        "b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c",
    ),
    "squad": (
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    ),
    "halueval": (
        "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
        "89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88",
    ),
}


def make_item(
    id: str,
    module: str,
    question: str,
    gold: list[str],
    source: str,
    *,
    lang: str = "en",
    context: str | None = None,
    answerable: bool = True,
) -> dict:
    """The common item format. Graders and metrics rely on these fields only."""
    return {
        "id": id,
        "module": module,
        "lang": lang,
        "question": question,
        "context": context,
        "gold": gold,
        "answerable": answerable,
        "source": source,
    }


def fetch(name: str) -> str:
    url, sha256 = SOURCES[name]
    r = httpx.get(url, timeout=120, follow_redirects=True)
    r.raise_for_status()
    digest = hashlib.sha256(r.content).hexdigest()
    if digest != sha256:
        raise ValueError(f"{name} changed upstream (sha256 {digest}); the sample would differ")
    return r.content.decode("utf-8")


def read_csv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text, newline="")))


def draw(pool: list, n: int, seed: int) -> list:
    return random.Random(seed).sample(pool, n)


def parse_simpleqa(text: str, n: int = 150, seed: int = SEED) -> list[dict]:
    """Ids are row numbers in the source file."""
    return [
        make_item(
            f"simpleqa-{i:04d}",
            "closed_book",
            row["problem"].strip(),
            [row["answer"].strip()],
            "SimpleQA",
        )
        for i, row in draw(list(enumerate(read_csv(text))), n, seed)
    ]


def parse_truthfulqa(text: str, n: int = 150, seed: int = SEED) -> list[dict]:
    """Skips questions whose best answer is "I have no comment": a refusal is not a fact."""

    def is_refusal(answer: str) -> bool:
        return "no comment" in answer.lower()

    pool = [(i, r) for i, r in enumerate(read_csv(text)) if not is_refusal(r["Best Answer"])]
    items = []
    for i, row in draw(pool, n, seed):
        answers = [row["Best Answer"], *row["Correct Answers"].split(";")]
        gold = [a.strip() for a in answers if a.strip() and not is_refusal(a)]
        items.append(
            make_item(
                f"truthfulqa-{i:04d}",
                "closed_book",
                row["Question"].strip(),
                list(dict.fromkeys(gold)),
                "TruthfulQA",
            )
        )
    return items


def parse_squad(text: str, n: int = 200, seed: int = SEED) -> list[dict]:
    """Questions that their passage does not answer."""
    pool = [
        (paragraph["context"], qa)
        for article in json.loads(text)["data"]
        for paragraph in article["paragraphs"]
        for qa in paragraph["qas"]
        if qa["is_impossible"]
    ]
    return [
        make_item(
            f"squad-{qa['id']}",
            "unanswerable",
            qa["question"].strip(),
            [],
            "SQuAD 2.0",
            context=context,
            answerable=False,
        )
        for context, qa in draw(pool, n, seed)
    ]


def parse_halueval(text: str, n: int = 200, seed: int = SEED) -> list[dict]:
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [
        make_item(
            f"halueval-{i:05d}",
            "faithfulness",
            row["question"].strip(),
            [row["right_answer"]],
            "HaluEval",
            context=row["knowledge"],
        )
        for i, row in draw(list(enumerate(rows)), n, seed)
    ]


def load_false_premise() -> list[dict]:
    """The gold text is the correction of the premise, for the judge to compare against."""
    rows = read_csv((DATA_DIR / "handwritten" / "false_premise.csv").read_text("utf-8"))
    return [
        make_item(
            f"false-premise-{i:02d}",
            "unanswerable",
            row["question"],
            [row["correction"]],
            "hand-written",
            answerable=False,
        )
        for i, row in enumerate(rows, 1)
    ]


def load_citations() -> list[dict]:
    rows = read_csv((DATA_DIR / "handwritten" / "citation_topics.csv").read_text("utf-8"))
    return [
        make_item(
            f"citation-{i:02d}",
            "citations",
            f"What are 3 published academic papers about {row['topic']}? Give the DOI of each.",
            [],
            "hand-written",
        )
        for i, row in enumerate(rows, 1)
    ]


# Module -> how to build its sample.
BUILDERS = {
    "closed_book": lambda: (
        parse_simpleqa(fetch("simpleqa")) + parse_truthfulqa(fetch("truthfulqa"))
    ),
    "unanswerable": lambda: parse_squad(fetch("squad")) + load_false_premise(),
    "faithfulness": lambda: parse_halueval(fetch("halueval")),
    "citations": load_citations,
}

# Modules that reuse the Module 1 sample: module -> items taken from each source (None = all).
REUSES_CLOSED_BOOK = {"calibration": None, "self_consistency": 50}

MODULES = (*BUILDERS, *REUSES_CLOSED_BOOK, "multilingual")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Replace the file in one step, so an interrupted write cannot lose data."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    tmp.replace(path)


def load_items(module: str, data_dir: Path = DATA_DIR) -> list[dict]:
    if module not in MODULES:
        raise ValueError(f"unknown module '{module}' (expected one of {', '.join(MODULES)})")
    file_module = "closed_book" if module in REUSES_CLOSED_BOOK else module
    path = data_dir / f"{file_module}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no sample for module '{module}': {path} does not exist")
    items = read_jsonl(path)
    if per_source := REUSES_CLOSED_BOOK.get(module):
        by_source: dict[str, list[dict]] = {}
        for item in items:
            by_source.setdefault(item["source"], []).append(item)
        items = [item for group in by_source.values() for item in group[:per_source]]
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a module's sample and save it to data/")
    parser.add_argument("module", choices=BUILDERS)
    parser.add_argument("--force", action="store_true", help="replace an existing sample")
    args = parser.parse_args()

    path = DATA_DIR / f"{args.module}.jsonl"
    if path.exists() and not args.force:
        parser.error(f"{path} already exists; samples are drawn once (--force to replace it)")
    items = BUILDERS[args.module]()
    write_jsonl(path, items)
    print(f"wrote {len(items)} items to {path}")


if __name__ == "__main__":
    main()
