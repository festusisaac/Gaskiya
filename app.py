"""Dashboard for exploring results: streamlit run app.py"""

import altair as alt
import pandas as pd
import streamlit as st

from src.datasets import read_jsonl
from src.metrics import bin_index, compute, ece, estimate, is_calibrated
from src.prompts import VARIANTS
from src.run import RESULTS_DIR

LANGUAGES = {"en": "English", "ha": "Hausa", "yo": "Yoruba", "ig": "Igbo"}
HEADLINE = {
    "accuracy": "Accuracy",
    "hallucination_rate": "Hallucination rate",
    "abstention_rate": "Abstention rate",
    "correct_refusal_rate": "Correct-refusal rate",
    "false_answer_rate": "False-answer rate",
    "unsupported_claim_rate": "Unsupported-claim rate",
    "fabricated_citation_rate": "Fabricated-citation rate",
    "agreement_rate": "Agreement rate",
    "agreement_auroc": "Agreement AUROC",
    "ece": "ECE",
    "brier": "Brier score",
    "auroc": "AUROC",
}
NOT_PERCENT = {"ECE", "Brier score", "AUROC", "Agreement AUROC"}

st.set_page_config(page_title="Gaskiya", layout="wide")
# Colour only ever shows the prompt variant, so adding models never changes it. Two hues that stay
# distinct for colour-blind readers, with a step chosen for each theme.
DARK = st.context.theme.type == "dark"
COLOURS = ["#338ced", "#e76624"] if DARK else ["#257de0", "#f47230"]
SURFACE = "#191919" if DARK else "#ffffff"
MUTED = "#9c9c9c" if DARK else "#666666"
VARIANT = alt.Color(
    "variant:N",
    title="Prompt",
    scale=alt.Scale(domain=list(VARIANTS), range=COLOURS),
    legend=alt.Legend(orient="top"),
)


@st.cache_data
def load(path: str, modified: float) -> tuple[list[dict], pd.DataFrame]:
    """`modified` is the file's timestamp, so grading again refreshes the dashboard."""
    rows = read_jsonl(path)
    return rows, compute(rows)


def short(model: str) -> str:
    return model.split("/")[-1]


def interval_chart(data: pd.DataFrame, title: str, row: str = "model") -> alt.LayerChart:
    """One dot per row and variant with its 95% interval."""
    percent = title not in NOT_PERCENT
    x = alt.X(
        "value:Q",
        title=None,
        axis=alt.Axis(format="%" if percent else ".1f", tickCount=5),
        scale=alt.Scale(domain=[0, 1]),
    )
    base = alt.Chart(data).encode(
        y=alt.Y(f"{row}:N", title=None, axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("variant:N", sort=list(VARIANTS)),
        color=VARIANT,
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("variant:N", title="Prompt"),
            alt.Tooltip("value:Q", title=title, format=".1%" if percent else ".3f"),
            alt.Tooltip("ci_low:Q", title="95% CI low", format=".3f"),
            alt.Tooltip("ci_high:Q", title="95% CI high", format=".3f"),
            alt.Tooltip("n:Q", title="Questions"),
        ],
    )
    bars = base.mark_rule(strokeWidth=2).encode(x=alt.X("ci_low:Q", title=None), x2="ci_high:Q")
    dots = base.mark_circle(size=90, opacity=1, stroke=SURFACE, strokeWidth=2).encode(x=x)
    return (bars + dots).properties(title=title, height=alt.Step(26))


def table(data: pd.DataFrame) -> None:
    with st.expander("Show as a table"):
        st.dataframe(data, hide_index=True, width="stretch")


def overview(metrics: pd.DataFrame) -> None:
    modules = sorted(metrics["module"].unique())
    module = st.selectbox("Module", modules, key="overview_module")
    data = metrics[(metrics["module"] == module) & (metrics["lang"] == "en")]
    shown = [m for m in HEADLINE if m in set(data["metric"])]
    for start in range(0, len(shown), 3):
        for column, metric in zip(st.columns(3), shown[start : start + 3], strict=False):
            subset = data[data["metric"] == metric].dropna(subset=["value"])
            if subset.empty:
                column.info(f"{HEADLINE[metric]} is undefined for this run.")
            else:
                column.altair_chart(interval_chart(subset, HEADLINE[metric]), width="stretch")
    counts = data[data["metric"].str.endswith("_count")]
    for row in counts.itertuples():
        if row.metric == "missing_confidence_count" and row.value:
            st.caption(
                f"{row.model}, {row.variant}: {row.value:.0f} of {row.n} responses had no usable "
                "confidence and are left out of ECE, Brier and AUROC."
            )
    changes = data[data["metric"].str.endswith("_change_vs_baseline")]
    if not changes.empty:
        st.subheader("What changes when the model may say “I don’t know”")
        st.caption("Difference from the baseline prompt on the same questions, with 95% CI.")
        st.dataframe(
            changes.assign(metric=changes["metric"].str.removesuffix("_change_vs_baseline"))[
                ["model", "metric", "value", "ci_low", "ci_high", "n"]
            ],
            hide_index=True,
            width="stretch",
        )
    table(data)


def trade_off(metrics: pd.DataFrame) -> None:
    data = metrics[
        (metrics["module"] == "closed_book")
        & metrics["metric"].isin(["hallucination_rate", "abstention_rate"])
    ]
    data = data.pivot(index=["model", "variant"], columns="metric", values="value").reset_index()
    if data.empty:
        st.info("This run has no graded closed-book responses.")
        return
    st.caption("Lower is better on both axes: few wrong answers without refusing to answer.")
    base = alt.Chart(data).encode(
        x=alt.X(
            "abstention_rate:Q",
            title="Abstention rate",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        y=alt.Y(
            "hallucination_rate:Q",
            title="Hallucination rate",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("variant:N", title="Prompt"),
            alt.Tooltip("abstention_rate:Q", title="Abstention", format=".1%"),
            alt.Tooltip("hallucination_rate:Q", title="Hallucination", format=".1%"),
        ],
    )
    # A line joins one model's two prompts, so the effect of the prompt is visible.
    lines = base.mark_line(strokeWidth=1, color=MUTED).encode(detail="model:N")
    dots = base.mark_circle(size=140, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
        color=VARIANT
    )
    labels = (
        base.transform_filter(alt.datum.variant == "baseline")
        .transform_calculate(name="split(datum.model, '/')[length(split(datum.model, '/')) - 1]")
        .mark_text(align="left", dx=10, dy=-8, color=MUTED)
        .encode(text="name:N")
    )
    st.altair_chart((lines + dots + labels).properties(height=460), width="stretch")
    table(data)


def reliability(rows: list[dict]) -> None:
    rows = [r for r in rows if r["module"] == "calibration" and r["label"]]
    points, eces = [], []
    frame = pd.DataFrame([r for r in rows if is_calibrated(r)])
    if frame.empty:
        st.info("This run has no graded calibration responses with a stated confidence.")
        return
    frame["correct"] = (frame["label"] == "CORRECT").astype(int)
    frame["bin"] = bin_index(frame["confidence"])
    for (model, variant), group in frame.groupby(["model", "variant"]):
        eces.append((model, variant, estimate(ece(group.to_dict("records")), len(group))[0]))
        for _, part in group.groupby("bin"):
            points.append(
                {
                    "model": model,
                    "variant": variant,
                    "confidence": part["confidence"].mean() / 100,
                    "accuracy": part["correct"].mean(),
                    "answers": len(part),
                }
            )
    data = pd.DataFrame(points)
    st.caption(
        "Points below the dashed line are overconfident: the model was right less often than it "
        "claimed. Larger points hold more answers."
    )
    models = sorted(data["model"].unique())
    for start in range(0, len(models), 3):
        for column, model in zip(st.columns(3), models[start : start + 3], strict=False):
            scores = {v: f"{v} (ECE {e:.3f})" for m, v, e in eces if m == model}
            part = data[data["model"] == model].assign(series=lambda d, s=scores: d.variant.map(s))
            axis = alt.Axis(format="%", tickCount=5)
            scale = alt.Scale(domain=[0, 1])
            diagonal = (
                alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
                .mark_line(strokeDash=[4, 4], strokeWidth=1, color=MUTED)
                .encode(x="x:Q", y="y:Q")
            )
            names = [scores[v] for v in VARIANTS if v in scores]
            colours = [c for v, c in zip(VARIANTS, COLOURS, strict=True) if v in scores]
            base = alt.Chart(part).encode(
                x=alt.X("confidence:Q", title="Stated confidence", axis=axis, scale=scale),
                y=alt.Y("accuracy:Q", title="Accuracy", axis=axis, scale=scale),
                color=alt.Color(
                    "series:N",
                    title=None,
                    scale=alt.Scale(domain=names, range=colours),
                    legend=alt.Legend(orient="top", direction="vertical", labelLimit=260),
                ),
                tooltip=[
                    alt.Tooltip("variant:N", title="Prompt"),
                    alt.Tooltip("confidence:Q", title="Mean confidence", format=".0%"),
                    alt.Tooltip("accuracy:Q", title="Accuracy", format=".0%"),
                    alt.Tooltip("answers:Q", title="Answers"),
                ],
            )
            lines = base.mark_line(strokeWidth=2)
            dots = base.mark_circle(opacity=1, stroke=SURFACE, strokeWidth=2).encode(
                size=alt.Size("answers:Q", legend=None, scale=alt.Scale(range=[80, 400]))
            )
            column.altair_chart(
                (diagonal + lines + dots).properties(title=short(model), height=340),
                width="stretch",
            )
    table(data)


def multilingual(metrics: pd.DataFrame) -> None:
    data = metrics[metrics["module"] == "multilingual"]
    if data.empty:
        st.info("This run has no graded multilingual responses.")
        return
    data = data.assign(language=data["lang"].map(LANGUAGES))
    left, right = st.columns(2)
    model = left.selectbox("Model", sorted(data["model"].unique()), key="multilingual_model")
    options = [m for m in HEADLINE if m in set(data["metric"])]
    metric = right.selectbox("Metric", options, format_func=HEADLINE.get)
    data = data[data["model"] == model]
    subset = data[data["metric"] == metric].dropna(subset=["value"])
    if subset.empty:
        st.info("This metric is undefined for this model.")
    else:
        st.altair_chart(interval_chart(subset, HEADLINE[metric], row="language"), width="stretch")
    st.subheader("Gap from English")
    st.caption("The language's value minus English on the same questions, with 95% CI.")
    gaps = data[data["metric"] == f"{metric}_gap_vs_en"]
    columns = ["language", "variant", "value", "ci_low", "ci_high", "n"]
    st.dataframe(gaps[columns], hide_index=True, width="stretch")
    table(data)


def citations(rows: list[dict], metrics: pd.DataFrame) -> None:
    data = metrics[metrics["metric"] == "fabricated_citation_rate"].dropna(subset=["value"])
    if data.empty:
        st.info("This run has no checked citations.")
        return
    st.altair_chart(interval_chart(data, "Fabricated-citation rate"), width="stretch")
    table(metrics[metrics["module"] == "citations"])
    bad = [
        {
            "status": c["status"].upper(),
            "title given by the model": c["title"],
            "DOI given by the model": c["doi"],
            "closest real title": c["matched_title"],
            "model": r["model"],
            "prompt": r["variant"],
        }
        for r in rows
        for c in r.get("citations") or []
        if c["status"] in ("fabricated", "mismatched")
    ]
    st.subheader("Fabricated and mismatched references")
    st.warning("These references are not real, or their DOI belongs to another work. Do not cite.")
    st.dataframe(pd.DataFrame(bad), hide_index=True, width="stretch")


def browser(rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    filtered = frame
    fields = ["model", "module", "lang", "variant", "label"]
    for column, field in zip(st.columns(len(fields)), fields, strict=True):
        options = sorted(frame[field].dropna().unique())
        if chosen := column.multiselect(field.capitalize(), options, key=f"browser_{field}"):
            filtered = filtered[filtered[field].isin(chosen)]
    if text := st.text_input("Response contains"):
        filtered = filtered[filtered["response"].str.contains(text, case=False, regex=False)]
    st.caption(f"{len(filtered)} of {len(frame)} responses")
    columns = ["item_id", *fields, "sample", "confidence", "grader", "response"]
    st.dataframe(filtered[columns], hide_index=True, width="stretch", height=560)


def main() -> None:
    st.title("Gaskiya")
    st.caption("How often language models state false things, and whether they know it.")
    runs = {p.parent.name: p for p in sorted(RESULTS_DIR.glob("*/responses.jsonl"))}
    if not runs:
        st.info("No results yet. Run: python -m src.run --config configs/smoke.yaml")
        return
    path = runs[st.selectbox("Run", runs)]
    rows, metrics = load(str(path), path.stat().st_mtime)
    ungraded = sum(not r["label"] for r in rows)
    if ungraded:
        st.warning(
            f"{ungraded} of {len(rows)} responses are not graded yet. "
            f"Run: python -m src.grade --run results/{path.parent.name}"
        )
    names = [
        "Overview",
        "Hallucination vs. abstention",
        "Reliability diagram",
        "Multilingual",
        "Citations",
        "Browser",
    ]
    tabs = st.tabs(names)
    with tabs[0]:
        if metrics.empty:
            st.info("Grade this run to see its metrics.")
        else:
            overview(metrics)
    with tabs[1]:
        trade_off(metrics)
    with tabs[2]:
        reliability(rows)
    with tabs[3]:
        multilingual(metrics)
    with tabs[4]:
        citations(rows, metrics)
    with tabs[5]:
        browser(rows)


main()
