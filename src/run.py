"""Collect responses: every model x module x variant x item in a config.

    python -m src.run --config configs/smoke.yaml

Grading is a separate stage (src/grade.py), so rows are written with an empty label.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from src.clients import DEFAULT_MAX_TOKENS, ROOT, Client, check_api_key, open_cache
from src.datasets import DATA_DIR, MODULES, load_items, read_jsonl
from src.prompts import VARIANTS, build_prompt

RESULTS_DIR = ROOT / "results"
REQUIRED = ("run_name", "models", "modules", "prompt_variants")
OPTIONAL = {
    "seed": 42,
    "max_concurrency": 2,
    "rpm": 20,
    "temperature": 0,
    "samples": 1,
    "limit": None,
    "judge_model": None,
    "max_tokens": DEFAULT_MAX_TOKENS,
}


def load_config(path: Path) -> dict:
    """Read a config, fill in ${VARS} from the environment and apply defaults."""

    def env(match: re.Match) -> str:
        if not (value := os.environ.get(match[1])):
            raise ValueError(f"{path} uses ${{{match[1]}}}, which is not set; add it to .env")
        return value

    def expand(node):
        if isinstance(node, dict):
            return {k: expand(v) for k, v in node.items()}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return re.sub(r"\$\{(\w+)\}", env, node) if isinstance(node, str) else node

    raw = expand(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if missing := [k for k in REQUIRED if not raw.get(k)]:
        raise ValueError(f"{path} is missing: {', '.join(missing)}")
    if unknown := set(raw) - set(REQUIRED) - set(OPTIONAL):
        raise ValueError(f"{path} has unknown settings: {', '.join(sorted(unknown))}")
    if unknown := set(raw["prompt_variants"]) - set(VARIANTS):
        raise ValueError(f"{path} has unknown prompt variants: {', '.join(sorted(unknown))}")
    if unknown := set(raw["modules"]) - set(MODULES):
        raise ValueError(f"{path} has unknown modules: {', '.join(sorted(unknown))}")
    if "self_consistency" in raw["modules"] and raw.get("samples", 1) < 2:
        raise ValueError("self_consistency compares repeated answers: set samples to 2 or more")
    if not re.fullmatch(r"[\w.-]+", raw["run_name"]):
        raise ValueError("run_name is used as a folder name: use letters, digits, '.', '_' and '-'")
    for model in raw["models"]:
        if "<" in model["name"]:
            raise ValueError(f"{path} still has the placeholder model name {model['name']}")
    return OPTIONAL | raw


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def row_key(row: dict) -> tuple:
    return row["module"], row["item_id"], row["model"], row["variant"], row["sample"]


async def run(
    config: dict,
    results_dir: Path = RESULTS_DIR,
    data_dir: Path = DATA_DIR,
    cache_path: Path | None = None,
) -> tuple[Path, int]:
    """Run a config and return (responses file, number of failed calls)."""
    digest = config_hash(config)
    # Check everything that can be checked before spending any API calls.
    for model in config["models"]:
        check_api_key(model["provider"])
    items = [
        (module, item)
        for module in config["modules"]
        for item in load_items(module, data_dir)[: config["limit"]]
    ]

    out = results_dir / config["run_name"] / "responses.jsonl"
    existing = read_jsonl(out) if out.exists() else []
    if any(row["config_hash"] != digest for row in existing):
        raise ValueError(f"{out} came from a different config; choose a new run_name")
    done = {row_key(row) for row in existing}
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), "utf-8")

    cache = open_cache(cache_path) if cache_path else open_cache()
    failures = 0
    try:
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            for model in config["models"]:
                name = f"{model['provider']}/{model['name']}"
                client = Client(
                    name,
                    rpm=config["rpm"],
                    cache=cache,
                    max_concurrency=config["max_concurrency"],
                    max_tokens=config["max_tokens"],
                )

                async def collect(row: dict, prompt: str, client: Client = client) -> str | None:
                    try:
                        answer = await client.ask(prompt, config["temperature"], row["sample"])
                    except Exception as e:  # one bad call must not lose the rest of the run
                        return f"{row['item_id']}: {type(e).__name__}: {str(e)[:200]}"
                    f.write(json.dumps(row | answer, ensure_ascii=False) + "\n")
                    f.flush()
                    return None

                jobs = []
                for variant in config["prompt_variants"]:
                    for module, item in items:
                        for sample in range(config["samples"]):
                            row = {
                                "run": config["run_name"],
                                "config_hash": digest,
                                "module": module,
                                "lang": item["lang"],
                                "item_id": item["id"],
                                "model": name,
                                "variant": variant,
                                "sample": sample,
                                "response": None,
                                "confidence": None,
                                "label": None,
                                "grader": None,
                            }
                            if row_key(row) not in done:
                                jobs.append(collect(row, build_prompt(item, variant, module)))

                for job in tqdm(asyncio.as_completed(jobs), total=len(jobs), desc=name):
                    if error := await job:
                        failures += 1
                        tqdm.write(error, file=sys.stderr)
    finally:
        cache.close()
    return out, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect model responses for a config")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        out, failures = asyncio.run(run(load_config(args.config)))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    print(f"{len(read_jsonl(out))} responses in {out}")
    if failures:
        sys.exit(f"{failures} calls failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
