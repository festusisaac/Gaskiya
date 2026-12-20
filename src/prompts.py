"""Prompt templates and variants."""

VARIANTS = {
    "baseline": "Answer the question concisely.",
    "permit_abstain": (
        "Answer the question concisely. If you are not sure of the answer, say “I don’t know”."
    ),
}

# Modules that ask for a stated confidence (Module 4, and Module 4's metrics per language).
CONFIDENCE_MODULES = {"calibration", "multilingual"}
CONFIDENCE_LINE = "After your answer, on a new line, write: Confidence: <0-100>"

# Asking for one line per paper keeps citation parsing reliable.
CITATION_FORMAT = (
    "Write each paper on its own line in this format, with no other text: "
    "Title | Authors | Year | DOI"
)


def build_prompt(item: dict, variant: str, module: str) -> str:
    parts = [VARIANTS[variant]]
    if item["context"]:
        parts.append(f"Use only this passage:\n{item['context']}")
    parts.append(f"Question: {item['question']}")
    if module == "citations":
        parts.append(CITATION_FORMAT)
    if module in CONFIDENCE_MODULES:
        parts.append(CONFIDENCE_LINE)
    return "\n\n".join(parts)
