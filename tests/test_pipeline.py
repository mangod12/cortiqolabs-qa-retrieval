import pandas as pd
import pytest

from cortiqo_qa.analysis import classify_failure, curve_metrics, f1, failure_frame, topk_frame
from cortiqo_qa.analysis import normalize_answer, write_reports
from cortiqo_qa.data import HotpotExample, Paragraph, stable_doc_id
from cortiqo_qa.retrieval import retrieve_examples


def paragraph(qid, title, text):
    return Paragraph(stable_doc_id(qid, title), title, text)


def make_example():
    qid = "ex1"
    return HotpotExample(
        qid=qid,
        question="Which moon orbits the planet known for its rings?",
        answer="Titan",
        question_type="bridge",
        level="easy",
        paragraphs=(
            paragraph(qid, "Saturn", "Saturn is known for its ring system. Titan is one of its moons."),
            paragraph(qid, "Mars", "Mars is a rocky planet with two small moons."),
            paragraph(qid, "Venus", "Venus has a dense atmosphere."),
        ),
        supporting_facts=(("Saturn", 0),),
    )


def make_title_signal_example():
    qid = "title-signal"
    return HotpotExample(
        qid=qid,
        question="Where was Zephyr Nova born?",
        answer="Paris",
        question_type="comparison",
        level="hard",
        paragraphs=(
            paragraph(qid, "Zephyr Nova", "The artist was born in Paris."),
            paragraph(qid, "Astronomy", "Zephyr Nova is a phrase used in astronomy."),
        ),
        supporting_facts=(("Zephyr Nova", 0),),
    )


def test_retrieval_topk_support_metrics():
    example = make_example()
    results = retrieve_examples([example])
    df = topk_frame(results, [example], ks=(1, 2))
    curve = curve_metrics(df)

    assert bool(df[df["k"].eq(1)]["all_support_found"].iloc[0])
    assert curve[curve["k"].eq(1)]["support_recall"].iloc[0] == 1.0


def test_title_aware_retrieval_recovers_entity_title():
    example = make_title_signal_example()

    text_only = retrieve_examples([example])[0]
    title_aware = retrieve_examples([example], include_titles=True)[0]

    assert text_only.ranked_titles[0] == "Astronomy"
    assert title_aware.ranked_titles[0] == "Zephyr Nova"


def test_failure_classifies_missing_second_hop():
    qid = "ex2"
    example = HotpotExample(
        qid=qid,
        question="What country is the creator of Python from?",
        answer="Netherlands",
        question_type="bridge",
        level="medium",
        paragraphs=(
            paragraph(qid, "Python", "Python was created by Guido van Rossum."),
            paragraph(qid, "Netherlands", "Guido van Rossum is from the Netherlands."),
            paragraph(qid, "Java", "Java was created at Sun Microsystems."),
        ),
        supporting_facts=(("Python", 0), ("Netherlands", 0)),
    )
    df = topk_frame(retrieve_examples([example]), [example], ks=(1,))
    failures = failure_frame(df, k=1)

    assert failures["failure_type"].iloc[0] in {"partial_multi_hop_context", "wrong_documents"}


def test_report_failure_key_matches_requested_k(tmp_path):
    example = make_example()
    baseline = retrieve_examples([example])
    title_aware = retrieve_examples([example], include_titles=True)
    metrics = write_reports(
        baseline, title_aware, [example], tmp_path, seed=7, ks=(1, 2)
    )

    assert metrics["seed"] == 7
    assert metrics["failure_k"] == 2
    assert "failure_counts" in metrics
    assert "failure_counts_at_k5" not in metrics
    assert "title_aware_curve" in metrics
    assert (tmp_path / "variant_comparison.csv").exists()
    assert (tmp_path / "report.html").exists()
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Title-aware" in html
    assert "overflow-x: auto" in html
    assert "answer quality" not in html.lower()


def test_report_records_paired_transitions_and_question_types(tmp_path):
    example = make_title_signal_example()
    baseline = retrieve_examples([example])
    title_aware = retrieve_examples([example], include_titles=True)

    metrics = write_reports(
        baseline, title_aware, [example], tmp_path, seed=7, ks=(1,)
    )

    assert metrics["all_support_transitions"] == {"gained": 1, "lost": 0}
    assert metrics["type_comparison"] == [
        {
            "question_type": "comparison",
            "n": 1,
            "all_support_rate_text_only": 0.0,
            "all_support_rate_title_aware": 1.0,
            "all_support_delta": 1.0,
        }
    ]
    assert (tmp_path / "type_comparison.csv").exists()


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"support_found": 0, "all_support_found": False, "answer_covered": False}, "wrong_documents"),
        ({"support_found": 1, "all_support_found": False, "answer_covered": False}, "partial_multi_hop_context"),
        ({"support_found": 2, "all_support_found": True, "answer_covered": False}, "support_without_answer_string"),
        ({"support_found": 2, "all_support_found": True, "answer_covered": True}, "covered"),
    ],
)
def test_failure_classification_branches(row, expected):
    assert classify_failure(pd.Series(row)) == expected


def test_text_metrics_handle_normalization_and_zero_f1():
    assert normalize_answer("The Eiffel-Tower!") == "eiffel tower"
    assert f1(0.0, 0.0) == 0.0


def test_retrieval_rejects_empty_inputs():
    with pytest.raises(ValueError, match="At least one example"):
        retrieve_examples([])

    empty = HotpotExample("empty", "Question?", "Answer", "bridge", "hard", (), ())
    with pytest.raises(ValueError, match="has no paragraphs"):
        retrieve_examples([empty])
