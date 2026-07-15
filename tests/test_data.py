import io
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from cortiqo_qa import data


def hotpot_item():
    return {
        "_id": "q1",
        "question": "  Where   is Paris? ",
        "answer": "France",
        "type": "bridge",
        "level": "hard",
        "context": [["Paris", ["Paris is in France."]]],
        "supporting_facts": [["Paris", 0]],
    }


def test_parse_hotpot_json_and_alias(tmp_path):
    path = tmp_path / "hotpot.json"
    path.write_text(json.dumps([hotpot_item()]), encoding="utf-8")

    example = data.parse_hotpot(path)[0]

    assert example.question == "Where is Paris?"
    assert example.paragraphs[0].text == "Paris is in France."
    assert example.supporting_titles == frozenset({"Paris"})


def test_parse_hotpot_parquet(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        [
            {
                "id": "q2",
                "question": "Who created Python?",
                "answer": "Guido van Rossum",
                "type": "bridge",
                "level": "hard",
                "context": {"title": ["Python"], "sentences": [["Python was created by Guido."]]},
                "supporting_facts": {"title": ["Python"], "sent_id": [0]},
            }
        ]
    )
    monkeypatch.setattr(pd, "read_parquet", lambda _path: frame)

    example = data.parse_hotpot_parquet(tmp_path / "fake.parquet")[0]

    assert example.qid == "q2"
    assert example.supporting_facts == (("Python", 0),)


def test_download_is_atomic(monkeypatch, tmp_path):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda _url, timeout: Response(b"payload"))
    destination = tmp_path / "dataset.bin"

    data._download("https://example.test/data", destination, timeout=1)

    assert destination.read_bytes() == b"payload"
    assert not Path(f"{destination}.tmp").exists()


def test_download_rejects_bad_checksum_and_removes_temporary_file(monkeypatch, tmp_path):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda _url, timeout: Response(b"bad"))
    destination = tmp_path / "dataset.bin"

    with pytest.raises(ValueError, match="checksum"):
        data._download(
            "https://example.test/data",
            destination,
            timeout=1,
            expected_sha256="0" * 64,
        )

    assert not destination.exists()
    assert not Path(f"{destination}.tmp").exists()


def test_cached_dataset_paths_skip_download(monkeypatch, tmp_path):
    json_path = tmp_path / "hotpot_dev_distractor_v1.json"
    parquet_path = tmp_path / "hotpot_dev_distractor_hf.parquet"
    json_path.write_text("[]", encoding="utf-8")
    parquet_path.write_bytes(b"cached")
    monkeypatch.setattr(
        data,
        "HOTPOT_HF_DEV_PARQUET_SHA256",
        hashlib.sha256(b"cached").hexdigest(),
    )
    monkeypatch.setattr(data, "_download", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))

    assert data.ensure_hotpot_dev(tmp_path) == json_path
    assert data.ensure_hotpot_dev_parquet(tmp_path) == parquet_path


def test_uncached_dataset_paths_use_declared_download_contract(monkeypatch, tmp_path):
    calls = []

    def fake_download(url, path, timeout, expected_sha256=None):
        calls.append((url, timeout, expected_sha256))
        path.write_bytes(b"downloaded")

    monkeypatch.setattr(data, "_download", fake_download)

    assert data.ensure_hotpot_dev(tmp_path).exists()
    assert data.ensure_hotpot_dev_parquet(tmp_path).exists()
    assert calls == [
        (data.HOTPOT_DEV_DISTRACTOR_URL, data.OFFICIAL_DOWNLOAD_TIMEOUT_SECONDS, None),
        (
            data.HOTPOT_HF_DEV_PARQUET_URL,
            data.FALLBACK_DOWNLOAD_TIMEOUT_SECONDS,
            data.HOTPOT_HF_DEV_PARQUET_SHA256,
        ),
    ]


def test_load_falls_back_to_parquet(monkeypatch, tmp_path, capsys):
    expected = [object()]
    monkeypatch.setattr(data, "ensure_hotpot_dev", lambda _dir: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(data, "ensure_hotpot_dev_parquet", lambda _dir: tmp_path / "fallback.parquet")
    monkeypatch.setattr(data, "parse_hotpot_parquet", lambda _path: expected)

    assert data.load_hotpot_dev(tmp_path) == expected
    assert "falling back" in capsys.readouterr().out


def test_choose_examples_is_deterministic_and_bounded():
    examples = [
        data.HotpotExample(
            qid=f"q{index}",
            question="Question",
            answer="Answer",
            question_type="bridge",
            level="hard",
            paragraphs=(),
            supporting_facts=(),
        )
        for index in range(5)
    ]

    first = data.choose_examples(examples, max_examples=3, seed=7)
    second = data.choose_examples(examples, max_examples=3, seed=7)

    assert first == second
    assert len(first) == 3
