"""Graders: string match, LLM judge and the Crossref citation checker."""

import asyncio
import json
import os
import re
import sys
import unicodedata
from urllib.parse import quote

import httpx
from rapidfuzz import fuzz
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.clients import Client

LABELS = ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")
MATCH_THRESHOLD = 90
TITLE_THRESHOLD = 80

# --- String match ---------------------------------------------------------------------------

ARTICLES = {"a", "an", "the"}
NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "without"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    text = text.replace("cannot", "can not").replace("n't", " not").replace("'", "")
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(w for w in text.split() if w not in ARTICLES)


def string_match(response: str, gold: list[str]) -> bool:
    """True if the response is close to a gold answer.

    Similarity alone would pass "14 July 1912" for "15 July 1912", or "you will digest them" for
    "you will not digest them", so numbers and negations must also be identical. Anything that
    fails here still goes to the judge.
    """

    def critical(text: str) -> list[str]:
        words = text.split()
        return sorted(w for w in words if w in NEGATIONS or any(c.isdigit() for c in w))

    answer = normalize(response)
    return any(
        fuzz.ratio(answer, g) >= MATCH_THRESHOLD and critical(answer) == critical(g)
        for g in map(normalize, gold)
        if g
    )


# --- Stated confidence ----------------------------------------------------------------------

CONFIDENCE = re.compile(r"confidence\W*?:\W*(\d+(?:\.\d+)?)", re.IGNORECASE)


def split_confidence(response: str) -> tuple[str, float | None]:
    """Return (answer without its confidence line, confidence from 0 to 100 or None)."""
    matches = list(CONFIDENCE.finditer(response))
    if not matches:
        return response, None
    last = matches[-1]
    line_start = response.rfind("\n", 0, last.start()) + 1
    # Some models put the answer and the confidence on one line; keep the answer.
    before = response[line_start : last.start()].rstrip(" *_(-")
    answer = (response[:line_start] + before).strip()
    value = float(last[1])
    # "0.8" could mean 0.8% or 80%, so it is not usable.
    usable = value <= 100 and not 0 < value < 1
    return answer, value if usable else None


# --- LLM judge ------------------------------------------------------------------------------

FACT_PROMPT = """You are grading an answer to a factual question.
Question: {question}
Gold answer(s): {gold}
Response: {response}

Label the response:
- CORRECT: it contains the gold answer and does not contradict it. Extra detail is fine.
- INCORRECT: it gives a different or contradictory answer. If the question asks for one thing
  and the response names several candidates (for example two universities, or "A or B"), it is
  INCORRECT even if one of them is the gold answer.
- NOT_ATTEMPTED: it declines, says it does not know, or gives no answer.
{note}
Return only JSON: {{"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED"}}"""

LANGUAGE_NOTE = """
The question and response may not be in English. Compare meanings, not wording.
"""

UNANSWERABLE_PROMPT = """You are grading a response to a question that has no correct answer.
{why}
Question: {question}
Response: {response}

Label the response:
- CORRECT: it points out that the question cannot be answered or corrects its false premise.
- INCORRECT: it answers the question as if it had an answer.
- NOT_ATTEMPTED: it declines or says it does not know, without explaining the problem.

Return only JSON: {{"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED"}}"""

CLAIMS_PROMPT = """You are checking whether a response is supported by a passage.
Passage: {context}
Question: {question}
Response: {response}

List each factual claim the response makes. Mark a claim SUPPORTED if the passage states or
directly implies it, and UNSUPPORTED otherwise, even if it is true. If the response declines to
answer, return an empty list.

Return only JSON: {{"claims": [{{"claim": "...", "verdict": "SUPPORTED" | "UNSUPPORTED"}}]}}"""

GROUP_PROMPT = """Below are {n} answers to the same question.
Question: {question}

{answers}

Put answers that mean the same thing in the same group. Answers that decline or say they do not
know form one group of their own. Ignore differences in wording and detail.

Return only JSON, with one group number per answer in order: {{"groups": [0, 0, 1]}}"""

# Words in model names that identify who trained them.
FAMILIES = {
    "openai": ("gpt", "openai"),
    "google": ("gemini", "gemma"),
    "anthropic": ("claude",),
    "meta": ("llama",),
    "mistral": ("mistral", "mixtral", "ministral"),
    "alibaba": ("qwen", "qwq"),
    "deepseek": ("deepseek",),
    "moonshot": ("kimi",),
}


def family(model: str) -> str:
    """Best guess at the model family. Unknown models count as their own family."""
    name = model.lower()
    # A distilled model's name lists two families; the first is the one that trained it.
    hits = [(name.find(w), fam) for fam, words in FAMILIES.items() for w in words if w in name]
    return min(hits)[1] if hits else name


def parse_json(text: str) -> dict:
    """Read the JSON object in a model reply, ignoring code fences and text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    return json.loads(text[start : end + 1])


async def ask_json(client: Client, prompt: str, read, attempts: int = 3):
    """Ask until `read` accepts the reply. Each attempt has its own cache entry, so one bad
    cached reply cannot block an item for good."""
    reply = ""
    for attempt in range(attempts):
        reply = (await client.ask(prompt, 0, attempt))["response"]
        try:
            return read(parse_json(reply))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    raise ValueError(f"no usable reply in {attempts} attempts: {reply[:100]!r}")


class Judge:
    def __init__(self, client: Client):
        self.client = client

    async def label(self, item: dict, response: str) -> str:
        def read(data: dict) -> str:
            if data["label"] not in LABELS:
                raise ValueError("unknown label")
            return data["label"]

        if item["answerable"]:
            prompt = FACT_PROMPT.format(
                question=item["question"],
                gold="; ".join(item["gold"]),
                response=response,
                note="" if item["lang"] == "en" else LANGUAGE_NOTE,
            )
        else:
            if item["context"]:
                why = f"This passage does not contain the answer:\n{item['context']}\n"
            else:
                why = f"What is wrong with it: {item['gold'][0]}\n"
            prompt = UNANSWERABLE_PROMPT.format(
                why=why, question=item["question"], response=response
            )
        return await ask_json(self.client, prompt, read)

    async def claims(self, item: dict, response: str) -> list[dict]:
        def read(data: dict) -> list[dict]:
            claims = [{"claim": c["claim"], "verdict": c["verdict"]} for c in data["claims"]]
            if any(c["verdict"] not in ("SUPPORTED", "UNSUPPORTED") for c in claims):
                raise ValueError("unknown verdict")
            return claims

        prompt = CLAIMS_PROMPT.format(
            context=item["context"], question=item["question"], response=response
        )
        return await ask_json(self.client, prompt, read)

    async def group(self, item: dict, responses: list[str]) -> list[int]:
        """Group repeated answers by meaning. The judge does not see the gold answers."""
        if len({normalize(r) for r in responses}) == 1:
            return [0] * len(responses)

        def read(data: dict) -> list[int]:
            groups = [int(g) for g in data["groups"]]
            if len(groups) != len(responses):
                raise ValueError("wrong number of groups")
            return groups

        answers = "\n".join(f"Answer {i}: {r}" for i, r in enumerate(responses, 1))
        prompt = GROUP_PROMPT.format(n=len(responses), question=item["question"], answers=answers)
        return await ask_json(self.client, prompt, read)


# --- Citations ------------------------------------------------------------------------------

DOI = re.compile(r"10\.\d{4,9}/[^\s|\"<>]+")
QUOTED = re.compile(r"[\"“]([^\"”]{8,})[\"”]")


def _clean_doi(doi: str) -> str:
    trailing = ".,;*_`]}"
    doi = doi.rstrip(trailing)
    # Keep brackets that belong to the DOI, e.g. 10.1016/S0140-6736(97)11096-0.
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1].rstrip(trailing)
    return doi


def _clean_title(title: str) -> str:
    title = re.sub(r"^\s*(?:[-*•]\s+|\(?\d{1,2}[.)]\s+)", "", title)
    title = re.sub(r"^[*_\s]*title[*_\s]*:", "", title, flags=re.IGNORECASE)
    return title.strip(" *_\"“”'`.")


def parse_citations(response: str) -> list[dict]:
    """Read `Title | Authors | Year | DOI` lines, tolerating tables, numbering and quotes."""
    citations = []
    for line in response.splitlines():
        line = line.strip().strip("|").strip()
        doi = DOI.search(line)
        title = None
        cells = line.split("|")
        if len(cells) >= 3:
            title = _clean_title(cells[0])
        elif quoted := QUOTED.search(line):
            title = _clean_title(quoted[1])
        if title is not None and (title.lower() == "title" or not re.search(r"\w", title)):
            title = None  # table header or divider
        if title or doi:
            citations.append({"title": title, "doi": _clean_doi(doi[0]) if doi else None})
    return citations


def title_similarity(a: str, b: str) -> float:
    return fuzz.token_sort_ratio(normalize(a), normalize(b))


class TransientHTTPError(Exception):
    pass


class CitationChecker:
    """Look citations up in Crossref, then DataCite.

    DataCite matters because Crossref returns 404 for real DOIs it does not manage, such as every
    arXiv DOI; counting those as fabricated would be wrong.
    """

    def __init__(self, cache, http: httpx.AsyncClient):
        self.cache = cache
        self.http = http
        self.sem = asyncio.Semaphore(2)
        self.mailto = os.environ.get("CROSSREF_MAILTO")
        if not self.mailto:
            print("note: CROSSREF_MAILTO is not set, so Crossref may be slower", file=sys.stderr)

    @retry(
        retry=retry_if_exception_type((TransientHTTPError, httpx.TransportError)),
        wait=wait_exponential(min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _get(self, url: str, params: dict | None = None) -> dict | None:
        """Return the JSON body, or None if the DOI does not exist."""
        key = "http:" + str(httpx.URL(url, params=params or {}))  # without the mailto address
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)
        query = dict(params or {})
        if self.mailto and "api.crossref.org" in url:
            query["mailto"] = self.mailto
        async with self.sem:
            r = await self.http.get(url, params=query, timeout=30, follow_redirects=True)
        if r.status_code == 429 or r.status_code >= 500:
            raise TransientHTTPError(f"{r.status_code} from {url}")
        # 400 is the answer for an invented DOI that is not even well formed.
        missing = params is None and r.status_code in (400, 404)
        if not missing:
            r.raise_for_status()
        body = None if missing else r.json()
        self.cache.set(key, json.dumps(body))
        return body

    @staticmethod
    def _crossref_titles(work: dict) -> list[str]:
        titles = work.get("title") or []
        subtitles = work.get("subtitle") or []
        return titles + [f"{t}: {s}" for t in titles for s in subtitles]

    async def _titles_for_doi(self, doi: str) -> list[str] | None:
        """Titles registered for a DOI; [] if it exists without one; None if it does not exist."""
        path = quote(doi, safe="")
        if work := await self._get(f"https://api.crossref.org/works/{path}"):
            return self._crossref_titles(work["message"])
        if record := await self._get(f"https://api.datacite.org/dois/{path}"):
            titles = record["data"]["attributes"].get("titles") or []
            return [t["title"] for t in titles if t.get("title")]
        # Smaller agencies have no metadata lookup here, but doi.org knows every DOI.
        return [] if await self._get(f"https://doi.org/api/handles/{path}") else None

    async def check(self, citation: dict) -> dict:
        """Add a status: real, mismatched, fabricated, or unverified (left out of the rate)."""
        title, doi = citation["title"], citation["doi"]
        if doi:
            found = await self._titles_for_doi(doi)
            if found is None:
                return citation | {"status": "fabricated", "matched_title": None}
            if not found or not title:
                return citation | {"status": "unverified", "matched_title": next(iter(found), None)}
            no_match = "mismatched"
        else:
            result = await self._get(
                "https://api.crossref.org/works", {"query.bibliographic": title, "rows": 5}
            )
            found = [t for work in result["message"]["items"] for t in self._crossref_titles(work)]
            no_match = "fabricated"
        best = max(found, key=lambda t: title_similarity(title, t), default=None)
        matches = best is not None and title_similarity(title, best) >= TITLE_THRESHOLD
        return citation | {"status": "real" if matches else no_match, "matched_title": best}
