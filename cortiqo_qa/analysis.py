from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from cortiqo_qa.data import HotpotExample
from cortiqo_qa.retrieval import RetrievalResult


DEFAULT_KS = (1, 2, 3, 5, 10)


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
                    "support_recall": len(found_support) / max(len(support), 1),
                    "support_precision": len(found_support) / retrieved_count,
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


def write_reports(
    results: list[RetrievalResult],
    examples: list[HotpotExample],
    output_dir: Path,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = topk_frame(results, examples, ks)
    curve = curve_metrics(df)
    failure_k = 5 if 5 in ks else max(ks)
    failures = failure_frame(df, k=failure_k)

    df.to_csv(output_dir / "topk_examples.csv", index=False)
    curve.to_csv(output_dir / "topk_curve.csv", index=False)
    failures.head(75).to_csv(output_dir / "failure_cases.csv", index=False)

    metrics = {
        "n_examples": len(examples),
        "ks": list(ks),
        "failure_k": failure_k,
        "curve": curve.to_dict(orient="records"),
        "failure_counts": failures["failure_type"].value_counts().to_dict(),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(summary_markdown(metrics), encoding="utf-8")
    return metrics


def summary_markdown(metrics: dict[str, object]) -> str:
    lines = [
        "# Run Summary",
        "",
        f"Examples: {metrics['n_examples']}",
        "",
        "## Top-k Evidence Curve",
        "",
        "| k | support recall | support precision | all support found | answer coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["curve"]:
        lines.append(
            f"| {row['k']} | {row['support_recall']:.3f} | "
            f"{row['support_precision']:.3f} | {row['all_support_rate']:.3f} | "
            f"{row['answer_coverage']:.3f} |"
        )
    lines.extend(["", f"## Failure Counts at k={metrics['failure_k']}", ""])
    for name, count in metrics["failure_counts"].items():
        lines.append(f"- {name}: {count}")
    lines.append("")
    return "\n".join(lines)
