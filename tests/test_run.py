from argparse import Namespace

import pytest

from cortiqo_qa import run
from cortiqo_qa.data import HotpotExample, Paragraph, stable_doc_id


def make_example():
    qid = "cli-example"
    return HotpotExample(
        qid=qid,
        question="Which moon orbits Saturn?",
        answer="Titan",
        question_type="bridge",
        level="easy",
        paragraphs=(
            Paragraph(stable_doc_id(qid, "Saturn"), "Saturn", "Titan is a moon of Saturn."),
            Paragraph(stable_doc_id(qid, "Mars"), "Mars", "Mars has two moons."),
        ),
        supporting_facts=(("Saturn", 0),),
    )


def args(tmp_path, *, max_examples=1, ks=(1, 2)):
    return Namespace(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "reports",
        max_examples=max_examples,
        seed=7,
        ks=list(ks),
    )


def test_main_runs_both_retrieval_variants(monkeypatch, tmp_path, capsys):
    example = make_example()
    monkeypatch.setattr(run, "parse_args", lambda: args(tmp_path))
    monkeypatch.setattr(run, "load_hotpot_dev", lambda _path: [example])

    run.main()

    output = capsys.readouterr().out
    assert "text-only" in output
    assert "title-aware" in output
    assert (tmp_path / "reports" / "variant_comparison.csv").exists()


@pytest.mark.parametrize(
    ("max_examples", "ks", "message"),
    [(0, (1,), "at least 1"), (1, (0,), "positive integers")],
)
def test_main_rejects_invalid_arguments(monkeypatch, tmp_path, max_examples, ks, message):
    monkeypatch.setattr(run, "parse_args", lambda: args(tmp_path, max_examples=max_examples, ks=ks))

    with pytest.raises(SystemExit, match=message):
        run.main()
