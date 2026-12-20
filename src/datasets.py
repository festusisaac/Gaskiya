"""Loaders that convert each source dataset into the common item format.

Build a module's sample once, then commit it:

    python -m src.datasets closed_book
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

SIMPLEQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
SIMPLEQA_SHA256 = "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"
# Half of Module 1's 300 items; the other half is reserved for TruthfulQA.
SIMPLEQA_SIZE = 150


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


def parse_simpleqa(text: str, n: int, seed: int) -> list[dict]:
    """Draw n random questions. Ids are row numbers in the source file."""
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    picked = random.Random(seed).sample(range(len(rows)), n)
    return [
        make_item(
            f"simpleqa-{i:04d}",
            "closed_book",
            rows[i]["problem"].strip(),
            [rows[i]["answer"].strip()],
            "SimpleQA",
        )
        for i in picked
    ]


def load_simpleqa(n: int = SIMPLEQA_SIZE, seed: int = SEED) -> list[dict]:
    r = httpx.get(SIMPLEQA_URL, timeout=60, follow_redirects=True)
    r.raise_for_status()
    digest = hashlib.sha256(r.content).hexdigest()
    if digest != SIMPLEQA_SHA256:
        raise ValueError(f"SimpleQA changed upstream (sha256 {digest}); the sample would differ")
    return parse_simpleqa(r.content.decode("utf-8"), n, seed)


# Module name -> the loaders whose items make up its sample.
LOADERS = {"closed_book": [load_simpleqa]}


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(module: str, data_dir: Path = DATA_DIR) -> list[dict]:
    path = data_dir / f"{module}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no sample for module '{module}': {path} does not exist")
    return read_jsonl(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a module's sample and save it to data/")
    parser.add_argument("module", choices=LOADERS)
    parser.add_argument("--force", action="store_true", help="replace an existing sample")
    args = parser.parse_args()

    path = DATA_DIR / f"{args.module}.jsonl"
    if path.exists() and not args.force:
        parser.error(f"{path} already exists; samples are drawn once (--force to replace it)")
    items = [item for loader in LOADERS[args.module] for item in loader()]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
    print(f"wrote {len(items)} items to {path}")


if __name__ == "__main__":
    main()
