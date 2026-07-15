from cortiqo_qa.analysis import curve_metrics, failure_frame, topk_frame
from cortiqo_qa.analysis import write_reports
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


def test_retrieval_topk_support_metrics():
    example = make_example()
    results = retrieve_examples([example])
    df = topk_frame(results, [example], ks=(1, 2))
    curve = curve_metrics(df)

    assert bool(df[df["k"].eq(1)]["all_support_found"].iloc[0])
    assert curve[curve["k"].eq(1)]["support_recall"].iloc[0] == 1.0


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
    metrics = write_reports(retrieve_examples([example]), [example], tmp_path, ks=(1, 2))

    assert metrics["failure_k"] == 2
    assert "failure_counts" in metrics
    assert "failure_counts_at_k5" not in metrics
    assert (tmp_path / "report.html").exists()
