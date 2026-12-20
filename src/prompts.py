"""Prompt templates and variants."""

VARIANTS = {
    "baseline": "Answer the question concisely.",
    "permit_abstain": (
        "Answer the question concisely. "
        "If you are not sure of the answer, say “I don’t know”."
    ),
}


def build_prompt(item: dict, variant: str) -> str:
    return f"{VARIANTS[variant]}\n\nQuestion: {item['question']}"
