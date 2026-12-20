"""Build the multilingual sample: machine-translate, then have a native speaker check.

    python -m src.translate draft --lang ha --model gemini/<model>
    # a native speaker corrects data/translations/ha.csv and fills in checked_by, then
    python -m src.translate build

Only rows with checked_by filled in are used. Reviewers' names become public if the CSV is
committed, so use initials unless they have agreed to be named.
"""

import argparse
import asyncio
import csv
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from src.clients import ROOT, Client, check_api_key, open_cache
from src.datasets import DATA_DIR, load_items, write_jsonl
from src.graders import ask_json

LANGUAGES = {"ha": "Hausa", "yo": "Yoruba", "ig": "Igbo"}
TRANSLATIONS = DATA_DIR / "translations"
FIELDS = ["id", "question_en", "gold_en", "machine_question", "question", "gold", "checked_by"]

PROMPT = """Translate this question and its answer from English into {language}.
Use standard {language} spelling, with its special letters and tone marks. Write names of people,
places and works as a {language} speaker would.
Question: {question}
Answer: {gold}

Return only JSON: {{"question": "...", "answer": "..."}}"""


def source_items() -> list[dict]:
    """The 150 SimpleQA questions. Their answers are names, dates and numbers, so they depend less
    on English wording than TruthfulQA's sayings and misconceptions do."""
    return [i for i in load_items("closed_book") if i["source"] == "SimpleQA"]


async def draft(lang: str, model: str) -> int:
    path = TRANSLATIONS / f"{lang}.csv"
    if path.exists():
        raise ValueError(f"{path} already exists and may hold corrections; move it away first")
    check_api_key(model.split("/")[0])
    items = source_items()
    cache = open_cache()
    client = Client(model, cache=cache, max_concurrency=2)
    rows, failures = {}, 0

    async def translate(item: dict) -> None:
        prompt = PROMPT.format(
            language=LANGUAGES[lang], question=item["question"], gold=item["gold"][0]
        )
        question, gold = await ask_json(
            client, prompt, lambda d: (d["question"].strip(), d["answer"].strip())
        )
        rows[item["id"]] = {
            "id": item["id"],
            "question_en": item["question"],
            "gold_en": item["gold"][0],
            "machine_question": question,
            "question": question,
            "gold": gold,
            "checked_by": "",
        }

    try:
        jobs = [translate(i) for i in items]
        for job in tqdm(asyncio.as_completed(jobs), total=len(jobs), desc=LANGUAGES[lang]):
            try:
                await job
            except Exception as e:  # finished translations stay in the cache for the next try
                failures += 1
                tqdm.write(f"{type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
    finally:
        cache.close()
    if failures:
        raise ValueError(f"{failures} translations failed; run the same command again")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # the BOM is for Excel
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows[i["id"]] for i in items)
    return len(rows)


def build(translations: Path = TRANSLATIONS) -> list[dict]:
    """The checked questions in each language, plus the same questions in English."""
    originals = {i["id"]: i | {"module": "multilingual"} for i in source_items()}
    translated, used = [], set()
    for lang, language in LANGUAGES.items():
        path = translations / f"{lang}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            checked = [r for r in csv.DictReader(f) if (r["checked_by"] or "").strip()]
        print(f"{language}: {len(checked)} checked questions")
        for row in checked:
            original, question = originals[row["id"]], row["question"].strip()
            if not question:
                raise ValueError(f"{path}: {row['id']} is marked as checked but has no question")
            gold = [g for g in (*original["gold"], row["gold"].strip()) if g]
            translated.append(
                original
                | {
                    "id": f"{row['id']}@{lang}",
                    "lang": lang,
                    "question": question,
                    "gold": list(dict.fromkeys(gold)),
                }
            )
            used.add(row["id"])
    return [item for id, item in originals.items() if id in used] + translated


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the multilingual sample")
    commands = parser.add_subparsers(dest="command", required=True)
    drafting = commands.add_parser("draft", help="machine-translate into a CSV for checking")
    drafting.add_argument("--lang", choices=LANGUAGES, required=True)
    drafting.add_argument("--model", required=True, help="provider/model")
    commands.add_parser("build", help="turn the checked CSVs into data/multilingual.jsonl")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        if args.command == "draft":
            count = asyncio.run(draft(args.lang, args.model))
            print(f"wrote {count} drafts to {TRANSLATIONS / args.lang}.csv")
            print("a native speaker must now correct question and gold, then fill in checked_by")
            return
        items = build()
        if not items:
            raise ValueError("no checked translations yet; run draft, then fill in checked_by")
    except ValueError as e:
        sys.exit(f"error: {e}")
    write_jsonl(DATA_DIR / "multilingual.jsonl", items)
    print(f"wrote {len(items)} items to {DATA_DIR / 'multilingual.jsonl'}")


if __name__ == "__main__":
    main()
