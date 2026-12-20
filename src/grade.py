"""Grade the responses of a run that are not yet graded.

    python -m src.grade --run results/baseline-v1

Judge replies and citation lookups are cached, so grading again only pays for what changed.
"""

import argparse
import asyncio
import os
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from src.clients import CACHE_PATH, DEFAULT_MAX_TOKENS, ROOT, Client, check_api_key, open_cache
from src.datasets import DATA_DIR, load_items, read_jsonl, write_jsonl
from src.graders import (
    CitationChecker,
    Judge,
    family,
    parse_citations,
    split_confidence,
    string_match,
)
from src.prompts import CONFIDENCE_MODULES

GRADED_FIELDS = ("label", "grader", "confidence", "claims", "citations", "group")


async def grade_row(row: dict, item: dict, judge: Judge, checker: CitationChecker) -> dict:
    """Return the fields to add to a row."""
    answer, confidence = row["response"], None
    if row["module"] in CONFIDENCE_MODULES:
        answer, confidence = split_confidence(answer)
    graded = {"confidence": confidence}

    if not answer.strip():
        # "Gives no answer" is NOT_ATTEMPTED. A reply cut off at max_tokens is marked as such,
        # so metrics can report it apart from deliberate refusals.
        grader = "truncated" if row.get("finish_reason") == "length" else "empty"
        return graded | {"label": "NOT_ATTEMPTED", "grader": grader}

    if row["module"] == "citations":
        citations = [await checker.check(c) for c in parse_citations(answer)]
        bad = any(c["status"] in ("fabricated", "mismatched") for c in citations)
        label = "INCORRECT" if bad else "CORRECT" if citations else "NOT_ATTEMPTED"
        return graded | {"label": label, "grader": "crossref", "citations": citations}

    if row["module"] == "faithfulness":
        claims = await judge.claims(item, answer)
        bad = any(c["verdict"] == "UNSUPPORTED" for c in claims)
        label = "INCORRECT" if bad else "CORRECT" if claims else "NOT_ATTEMPTED"
        return graded | {"label": label, "grader": "judge", "claims": claims}

    if item["answerable"] and string_match(answer, item["gold"]):
        return graded | {"label": "CORRECT", "grader": "string_match"}
    return graded | {"label": await judge.label(item, answer), "grader": "judge"}


async def grade(
    run_dir: Path,
    judge_model: str | None = None,
    regrade: bool = False,
    data_dir: Path = DATA_DIR,
    cache_path: Path = CACHE_PATH,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[int, int]:
    """Grade a run in place. Return (number of rows graded, number of failures)."""
    path = run_dir / "responses.jsonl"
    config = yaml.safe_load((run_dir / "config.yaml").read_text("utf-8"))
    rows = read_jsonl(path)
    judge_model = judge_model or config["judge_model"] or os.environ.get("JUDGE_MODEL")
    if not judge_model or "/" not in judge_model:
        raise ValueError("set JUDGE_MODEL in .env (or pass --judge) as provider/model")
    check_api_key(judge_model.split("/")[0])
    for model in sorted({r["model"] for r in rows}):
        if family(model) == family(judge_model):
            print(
                f"warning: judge {judge_model} is from the same family as {model}; "
                "use a different family for reported results",
                file=sys.stderr,
            )

    if regrade:
        for row in rows:
            row.update({k: None for k in GRADED_FIELDS if k in row})
    items = {(m, i["id"]): i for m in {r["module"] for r in rows} for i in load_items(m, data_dir)}
    done = failures = 0

    async def attempt(job, name: str) -> bool:
        try:
            await job
            return True
        except Exception as e:  # leave it ungraded; the next run retries it
            tqdm.write(f"{name}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            return False

    cache = open_cache(cache_path)
    headers = {"User-Agent": "gaskiya"}
    try:
        async with httpx.AsyncClient(headers=headers, transport=transport) as http:
            judge = Judge(
                Client(
                    judge_model,
                    rpm=config["rpm"],
                    cache=cache,
                    max_concurrency=config["max_concurrency"],
                    max_tokens=config.get("max_tokens", DEFAULT_MAX_TOKENS),
                )
            )
            has_citations = any(r["module"] == "citations" for r in rows)
            checker = CitationChecker(cache, http) if has_citations else None

            async def grade_one(row: dict) -> None:
                item = items[row["module"], row["item_id"]]
                row.update(await grade_row(row, item, judge, checker))

            async def group_one(samples: list[dict]) -> None:
                item = items["self_consistency", samples[0]["item_id"]]
                groups = await judge.group(item, [s["response"] for s in samples])
                for sample, group in zip(samples, groups, strict=True):
                    sample["group"] = group

            jobs = [attempt(grade_one(r), r["item_id"]) for r in rows if not r["label"]]
            for job in tqdm(asyncio.as_completed(jobs), total=len(jobs), desc="grading"):
                ok = await job
                done, failures = done + ok, failures + (not ok)

            # Module 5 also needs to know which of the repeated answers agree.
            repeated = defaultdict(list)
            for row in rows:
                if row["module"] == "self_consistency":
                    repeated[row["item_id"], row["model"], row["variant"]].append(row)
            jobs = [
                attempt(group_one(sorted(samples, key=lambda r: r["sample"])), key[0])
                for key, samples in repeated.items()
                if len(samples) == config["samples"]
                and any(r.get("group") is None for r in samples)
            ]
            if jobs:
                for job in tqdm(asyncio.as_completed(jobs), total=len(jobs), desc="grouping"):
                    failures += not await job
    finally:
        write_jsonl(path, rows)  # keep what was graded, even if interrupted
        cache.close()
    return done, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade the ungraded responses of a run")
    parser.add_argument("--run", type=Path, required=True, help="e.g. results/baseline-v1")
    parser.add_argument("--judge", help="provider/model (default: the config's judge_model)")
    parser.add_argument(
        "--regrade",
        action="store_true",
        help="grade every row again, e.g. after changing the judge prompt",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        done, failures = asyncio.run(grade(args.run, args.judge, args.regrade))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    print(f"graded {done} responses")
    if failures:
        sys.exit(f"{failures} could not be graded; run the same command again to retry them")


if __name__ == "__main__":
    main()
