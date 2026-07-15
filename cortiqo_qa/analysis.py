from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

from cortiqo_qa.data import HotpotExample
from cortiqo_qa.retrieval import RetrievalResult


DEFAULT_KS = (1, 2, 3, 5, 10)
REPORT_STYLE = """
* { box-sizing: border-box; }
body { font-family: Arial, sans-serif; margin: 32px auto; padding: 0 24px; max-width: 1040px; color: #172033; }
h1, h2 { margin-bottom: 8px; }
.meta { color: #536078; }
.table-wrap { max-width: 100%; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; min-width: 680px; margin-top: 16px; }
th, td { border: 1px solid #d7dce5; padding: 8px 10px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #f3f5f8; }
svg { width: 100%; max-width: 860px; height: auto; border: 1px solid #d7dce5; }
.baseline { color: #1d4ed8; }
.title-aware { color: #047857; }
@media (max-width: 540px) { body { margin: 20px auto; padding: 0 16px; } h1 { font-size: 1.75rem; } }
"""
REPORT_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="icon" href="data:,">
  <title>The Missing Second Hop</title>
  <style>{style}</style>
</head>
<body>
  <h1>The Missing Second Hop</h1>
  <p class="meta">Text-only versus title-aware TF-IDF retrieval over {n_examples} HotpotQA distractor examples.</p>
  <h2>Complete supporting-page retrieval</h2>
  <svg viewBox="0 0 820 320" role="img" aria-label="Title-aware retrieval finds complete supporting evidence more often than text-only retrieval">
    <line x1="50" y1="280" x2="780" y2="280" stroke="#657083" />
    <line x1="50" y1="40" x2="50" y2="280" stroke="#657083" />
    <polyline points="{points}" fill="none" stroke="#1d4ed8" stroke-width="4" />
    <polyline points="{title_points}" fill="none" stroke="#047857" stroke-width="4" />
    <text x="60" y="60" class="baseline">text-only</text>
    <text x="60" y="82" class="title-aware">title-aware</text>
    <text x="752" y="305">k</text>
  </svg>
  <div class="table-wrap"><table>
    <thead><tr><th>k</th><th>text-only all support</th><th>title-aware all support</th><th>delta</th><th>text-only answer coverage</th><th>title-aware answer coverage</th></tr></thead>
    <tbody>{comparison_rows}</tbody>
  </table></div>
  <h2>Where title signals help</h2>
  <p>At k={failure_k}, complete support was gained for {gained} questions and lost for {lost}.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>question type</th><th>n</th><th>text-only</th><th>title-aware</th><th>delta</th></tr></thead>
    <tbody>{type_rows}</tbody>
  </table></div>
  <h2>Failure counts at k={failure_k}</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>failure</th><th>text-only</th><th>title-aware</th></tr></thead>
    <tbody>{failure_rows}</tbody>
  </table></div>
  {example_html}
</body>
</html>
"""


class CurveRow(TypedDict):
    k: int
    n: int
    support_recall: float
    support_precision: float
    support_f1: float
    all_support_rate: float
    answer_coverage: float


class FailureExample(TypedDict):
    question: str
    answer: str
    missing_support_titles: str
    top_titles: str


class TypeComparisonRow(TypedDict):
    question_type: str
    n: int
    all_support_rate_text_only: float
    all_support_rate_title_aware: float
    all_support_delta: float


class TransitionCounts(TypedDict):
    gained: int
    lost: int


class ReportMetrics(TypedDict):
    n_examples: int
    seed: int
    ks: list[int]
    failure_k: int
    curve: list[CurveRow]
    title_aware_curve: list[CurveRow]
    failure_counts: dict[str, int]
    title_aware_failure_counts: dict[str, int]
    all_support_transitions: TransitionCounts
    type_comparison: list[TypeComparisonRow]
    representative_failure: FailureExample | None


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def topk_frame(
    results: list[RetrievalResult],
    examples: list[HotpotExample],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> pd.DataFrame:
    paragraphs_by_qid = {
        example.qid: {paragraph.title: paragraph.text for paragraph in example.paragraphs}
        for example in examples
    }
    rows: list[dict[str, object]] = []
    for result in results:
        support = set(result.support_titles)
        answer = normalize_answer(result.answer)
        for k in ks:
            top_titles = result.ranked_titles[:k]
            found_support = support.intersection(top_titles)
            top_text = " ".join(paragraphs_by_qid[result.qid][title] for title in top_titles)
            answer_covered = bool(answer) and answer in normalize_answer(top_text)
            retrieved_count = max(len(top_titles), 1)
            support_recall = len(found_support) / max(len(support), 1)
            support_precision = len(found_support) / retrieved_count
            rows.append(
                {
                    "qid": result.qid,
                    "question": result.question,
                    "answer": result.answer,
                    "question_type": result.question_type,
                    "level": result.level,
                    "k": k,
                    "support_needed": len(support),
                    "support_found": len(found_support),
                    "support_recall": support_recall,
                    "support_precision": support_precision,
                    "support_f1": f1(support_precision, support_recall),
                    "all_support_found": found_support == support,
                    "answer_covered": answer_covered,
                    "top_titles": " | ".join(top_titles),
                    "missing_support_titles": " | ".join(sorted(support.difference(top_titles))),
                }
            )
    return pd.DataFrame(rows)


def curve_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("k")
        .agg(
            n=("qid", "count"),
            support_recall=("support_recall", "mean"),
            support_precision=("support_precision", "mean"),
            support_f1=("support_f1", "mean"),
            all_support_rate=("all_support_found", "mean"),
            answer_coverage=("answer_covered", "mean"),
        )
        .reset_index()
    )


def failure_frame(df: pd.DataFrame, k: int) -> pd.DataFrame:
    at_k = df[df["k"].eq(k)].copy()
    at_k["failure_type"] = at_k.apply(classify_failure, axis=1)
    columns = [
        "qid",
        "question",
        "answer",
        "question_type",
        "level",
        "failure_type",
        "support_recall",
        "support_precision",
        "answer_covered",
        "missing_support_titles",
        "top_titles",
    ]
    failures = at_k[~at_k["all_support_found"] | ~at_k["answer_covered"]]
    return failures[columns].sort_values(["failure_type", "support_recall"])


def classify_failure(row: pd.Series) -> str:
    if row["support_found"] == 0:
        return "wrong_documents"
    if not row["all_support_found"]:
        return "partial_multi_hop_context"
    if not row["answer_covered"]:
        return "support_without_answer_string"
    return "covered"


def f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def write_reports(
    results: list[RetrievalResult],
    title_aware_results: list[RetrievalResult],
    examples: list[HotpotExample],
    output_dir: Path,
    seed: int,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> ReportMetrics:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = topk_frame(results, examples, ks)
    title_aware_df = topk_frame(title_aware_results, examples, ks)
    curve = curve_metrics(df)
    title_aware_curve = curve_metrics(title_aware_df)
    failure_k = 5 if 5 in ks else max(ks)
    failures = failure_frame(df, k=failure_k)
    title_aware_failures = failure_frame(title_aware_df, k=failure_k)
    paired = paired_at_k(df, title_aware_df, failure_k)
    types = type_comparison(paired)

    write_tabular_outputs(
        output_dir,
        df,
        title_aware_df,
        curve,
        title_aware_curve,
        failures,
        title_aware_failures,
        types,
    )
    metrics = build_report_metrics(
        examples,
        seed,
        ks,
        failure_k,
        curve,
        title_aware_curve,
        failures,
        title_aware_failures,
        paired,
        types,
    )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(summary_markdown(metrics), encoding="utf-8")
    (output_dir / "report.html").write_text(report_html(metrics), encoding="utf-8")
    return metrics


def build_report_metrics(
    examples: list[HotpotExample],
    seed: int,
    ks: tuple[int, ...],
    failure_k: int,
    curve: pd.DataFrame,
    title_aware_curve: pd.DataFrame,
    failures: pd.DataFrame,
    title_aware_failures: pd.DataFrame,
    paired: pd.DataFrame,
    types: pd.DataFrame,
) -> ReportMetrics:
    return {
        "n_examples": len(examples),
        "seed": seed,
        "ks": list(ks),
        "failure_k": failure_k,
        "curve": cast(list[CurveRow], curve.to_dict(orient="records")),
        "title_aware_curve": cast(
            list[CurveRow], title_aware_curve.to_dict(orient="records")
        ),
        "failure_counts": cast(
            dict[str, int], failures["failure_type"].value_counts().to_dict()
        ),
        "title_aware_failure_counts": cast(
            dict[str, int],
            title_aware_failures["failure_type"].value_counts().to_dict(),
        ),
        "all_support_transitions": transition_counts(paired),
        "type_comparison": cast(
            list[TypeComparisonRow], types.to_dict(orient="records")
        ),
        "representative_failure": representative_failure(failures),
    }


def write_tabular_outputs(
    output_dir: Path,
    baseline: pd.DataFrame,
    title_aware: pd.DataFrame,
    curve: pd.DataFrame,
    title_curve: pd.DataFrame,
    failures: pd.DataFrame,
    title_failures: pd.DataFrame,
    types: pd.DataFrame,
) -> None:
    baseline.to_csv(output_dir / "topk_examples.csv", index=False)
    title_aware.to_csv(output_dir / "title_aware_topk_examples.csv", index=False)
    curve.to_csv(output_dir / "topk_curve.csv", index=False)
    title_curve.to_csv(output_dir / "title_aware_curve.csv", index=False)
    variant_comparison(curve, title_curve).to_csv(
        output_dir / "variant_comparison.csv", index=False
    )
    types.to_csv(output_dir / "type_comparison.csv", index=False)
    failures.head(75).to_csv(output_dir / "failure_cases.csv", index=False)
    title_failures.head(75).to_csv(
        output_dir / "title_aware_failure_cases.csv", index=False
    )


def variant_comparison(baseline: pd.DataFrame, title_aware: pd.DataFrame) -> pd.DataFrame:
    columns = ["k", "all_support_rate", "answer_coverage", "support_f1"]
    comparison = baseline[columns].merge(
        title_aware[columns],
        on="k",
        suffixes=("_text_only", "_title_aware"),
    )
    comparison["all_support_delta"] = (
        comparison["all_support_rate_title_aware"]
        - comparison["all_support_rate_text_only"]
    )
    return comparison


def paired_at_k(baseline: pd.DataFrame, title_aware: pd.DataFrame, k: int) -> pd.DataFrame:
    baseline_at_k = baseline[baseline["k"].eq(k)][
        ["qid", "question_type", "all_support_found"]
    ]
    title_aware_at_k = title_aware[title_aware["k"].eq(k)][
        ["qid", "all_support_found"]
    ]
    return baseline_at_k.merge(
        title_aware_at_k,
        on="qid",
        suffixes=("_text_only", "_title_aware"),
        validate="one_to_one",
    )


def transition_counts(paired: pd.DataFrame) -> TransitionCounts:
    baseline = paired["all_support_found_text_only"].astype(bool)
    title_aware = paired["all_support_found_title_aware"].astype(bool)
    return {
        "gained": int((~baseline & title_aware).sum()),
        "lost": int((baseline & ~title_aware).sum()),
    }


def type_comparison(paired: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        paired.groupby("question_type")
        .agg(
            n=("qid", "count"),
            all_support_rate_text_only=("all_support_found_text_only", "mean"),
            all_support_rate_title_aware=("all_support_found_title_aware", "mean"),
        )
        .reset_index()
    )
    grouped["all_support_delta"] = (
        grouped["all_support_rate_title_aware"]
        - grouped["all_support_rate_text_only"]
    )
    return grouped


def representative_failure(failures: pd.DataFrame) -> FailureExample | None:
    partial = failures[failures["failure_type"].eq("partial_multi_hop_context")]
    if partial.empty:
        return None
    row = partial.iloc[0]
    return {
        "question": str(row["question"]),
        "answer": str(row["answer"]),
        "missing_support_titles": str(row["missing_support_titles"]),
        "top_titles": str(row["top_titles"]),
    }


def summary_markdown(metrics: ReportMetrics) -> str:
    lines = [
        "# Run Summary",
        "",
        f"Examples: {metrics['n_examples']}",
        "",
        "## Retrieval Variant Comparison",
        "",
        "| k | text-only all support | title-aware all support | delta | text-only answer coverage | title-aware answer coverage |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for baseline, title_aware in zip(metrics["curve"], metrics["title_aware_curve"]):
        delta = title_aware["all_support_rate"] - baseline["all_support_rate"]
        lines.append(
            f"| {baseline['k']} | {baseline['all_support_rate']:.3f} | "
            f"{title_aware['all_support_rate']:.3f} | {delta:+.3f} | "
            f"{baseline['answer_coverage']:.3f} | "
            f"{title_aware['answer_coverage']:.3f} |"
        )
    transitions = metrics["all_support_transitions"]
    lines.extend(
        [
            "",
            f"Paired changes at k={metrics['failure_k']}: "
            f"{transitions['gained']} gained complete support; "
            f"{transitions['lost']} lost it.",
            "",
            "## Complete Support by Question Type",
            "",
            "| type | n | text-only | title-aware | delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics["type_comparison"]:
        lines.append(
            f"| {row['question_type']} | {row['n']} | "
            f"{row['all_support_rate_text_only']:.3f} | "
            f"{row['all_support_rate_title_aware']:.3f} | "
            f"{row['all_support_delta']:+.3f} |"
        )
    lines.extend(["", f"## Text-only Failure Counts at k={metrics['failure_k']}", ""])
    for name, count in metrics["failure_counts"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", f"## Title-aware Failure Counts at k={metrics['failure_k']}", ""])
    for name, count in metrics["title_aware_failure_counts"].items():
        lines.append(f"- {name}: {count}")
    lines.append("")
    return "\n".join(lines)


def report_html(metrics: ReportMetrics) -> str:
    points, title_points = chart_points(metrics)
    transitions = metrics["all_support_transitions"]
    return REPORT_TEMPLATE.format(
        style=REPORT_STYLE,
        n_examples=metrics["n_examples"],
        points=points,
        title_points=title_points,
        comparison_rows=comparison_html_rows(metrics),
        failure_k=metrics["failure_k"],
        gained=transitions["gained"],
        lost=transitions["lost"],
        type_rows=type_html_rows(metrics),
        failure_rows=failure_html_rows(metrics),
        example_html=failure_example_html(metrics["representative_failure"]),
    )


def chart_points(metrics: ReportMetrics) -> tuple[str, str]:
    max_k = max(row["k"] for row in metrics["curve"])
    points = " ".join(
        f"{50 + (row['k'] / max_k) * 700:.1f},{280 - row['all_support_rate'] * 220:.1f}"
        for row in metrics["curve"]
    )
    title_points = " ".join(
        f"{50 + (row['k'] / max_k) * 700:.1f},{280 - row['all_support_rate'] * 220:.1f}"
        for row in metrics["title_aware_curve"]
    )
    return points, title_points


def comparison_html_rows(metrics: ReportMetrics) -> str:
    return "\n".join(
        "<tr>"
        f"<td>{baseline['k']}</td>"
        f"<td>{baseline['all_support_rate']:.3f}</td>"
        f"<td>{title_aware['all_support_rate']:.3f}</td>"
        f"<td>{title_aware['all_support_rate'] - baseline['all_support_rate']:+.3f}</td>"
        f"<td>{baseline['answer_coverage']:.3f}</td>"
        f"<td>{title_aware['answer_coverage']:.3f}</td>"
        "</tr>"
        for baseline, title_aware in zip(metrics["curve"], metrics["title_aware_curve"])
    )


def type_html_rows(metrics: ReportMetrics) -> str:
    return "\n".join(
        "<tr>"
        f"<td>{escape(row['question_type'])}</td>"
        f"<td>{row['n']}</td>"
        f"<td>{row['all_support_rate_text_only']:.3f}</td>"
        f"<td>{row['all_support_rate_title_aware']:.3f}</td>"
        f"<td>{row['all_support_delta']:+.3f}</td>"
        "</tr>"
        for row in metrics["type_comparison"]
    )


def failure_html_rows(metrics: ReportMetrics) -> str:
    failure_names = sorted(
        set(metrics["failure_counts"]) | set(metrics["title_aware_failure_counts"])
    )
    return "\n".join(
        "<tr>"
        f"<td>{escape(name)}</td>"
        f"<td>{metrics['failure_counts'].get(name, 0)}</td>"
        f"<td>{metrics['title_aware_failure_counts'].get(name, 0)}</td>"
        "</tr>"
        for name in failure_names
    )


def failure_example_html(example: FailureExample | None) -> str:
    if not example:
        return ""
    return (
        "<h2>Representative text-only failure</h2>"
        f"<p><strong>Question:</strong> {escape(example['question'])}</p>"
        f"<p><strong>Missing support:</strong> {escape(example['missing_support_titles'])}</p>"
        f"<p><strong>Retrieved:</strong> {escape(example['top_titles'])}</p>"
    )
