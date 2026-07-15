from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path


HOTPOT_DEV_DISTRACTOR_URL = (
    "https://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
)
HOTPOT_HF_DEV_PARQUET_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/"
    "distractor/validation-00000-of-00001.parquet"
)
HOTPOT_HF_DEV_PARQUET_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
OFFICIAL_DOWNLOAD_TIMEOUT_SECONDS = 10
FALLBACK_DOWNLOAD_TIMEOUT_SECONDS = 90


@dataclass(frozen=True)
class Paragraph:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class HotpotExample:
    qid: str
    question: str
    answer: str
    question_type: str
    level: str
    paragraphs: tuple[Paragraph, ...]
    supporting_facts: tuple[tuple[str, int], ...]

    @property
    def supporting_titles(self) -> frozenset[str]:
        return frozenset(title for title, _ in self.supporting_facts)


def stable_doc_id(qid: str, title: str) -> str:
    payload = f"{qid}\n{title}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def ensure_hotpot_dev(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "hotpot_dev_distractor_v1.json"
    if path.exists():
        return path
    _download(HOTPOT_DEV_DISTRACTOR_URL, path, timeout=OFFICIAL_DOWNLOAD_TIMEOUT_SECONDS)
    return path


def load_hotpot_dev(data_dir: Path) -> list[HotpotExample]:
    try:
        return parse_hotpot_json(ensure_hotpot_dev(data_dir))
    except Exception as exc:
        print(f"CMU JSON download unavailable, falling back to Hugging Face parquet: {exc}")
        return parse_hotpot_parquet(ensure_hotpot_dev_parquet(data_dir))


def ensure_hotpot_dev_parquet(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "hotpot_dev_distractor_hf.parquet"
    if path.exists():
        _verify_sha256(path, HOTPOT_HF_DEV_PARQUET_SHA256)
        return path
    _download(
        HOTPOT_HF_DEV_PARQUET_URL,
        path,
        timeout=FALLBACK_DOWNLOAD_TIMEOUT_SECONDS,
        expected_sha256=HOTPOT_HF_DEV_PARQUET_SHA256,
    )
    return path


def _download(
    url: str,
    path: Path,
    timeout: int,
    expected_sha256: str | None = None,
) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with temp_path.open("wb") as out:
                shutil.copyfileobj(response, out)
        if expected_sha256:
            _verify_sha256(temp_path, expected_sha256)
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _verify_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Dataset checksum mismatch for {path}: expected {expected}, got {actual}")


def parse_hotpot(path: Path) -> list[HotpotExample]:
    return parse_hotpot_json(path)


def parse_hotpot_json(path: Path) -> list[HotpotExample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    examples: list[HotpotExample] = []
    for item in raw:
        qid = item["_id"]
        paragraphs = tuple(
            Paragraph(
                doc_id=stable_doc_id(qid, title),
                title=title,
                text=" ".join(" ".join(sentences).split()),
            )
            for title, sentences in item["context"]
        )
        examples.append(
            HotpotExample(
                qid=qid,
                question=" ".join(item["question"].split()),
                answer=str(item["answer"]),
                question_type=item.get("type", "unknown"),
                level=item.get("level", "unknown"),
                paragraphs=paragraphs,
                supporting_facts=tuple((title, int(sent_idx)) for title, sent_idx in item["supporting_facts"]),
            )
        )
    return examples


def parse_hotpot_parquet(path: Path) -> list[HotpotExample]:
    import pandas as pd

    df = pd.read_parquet(path)
    examples: list[HotpotExample] = []
    for item in df.to_dict(orient="records"):
        qid = item["id"]
        context = item["context"]
        support = item["supporting_facts"]
        titles = list(context["title"])
        sentence_groups = list(context["sentences"])
        paragraphs = tuple(
            Paragraph(
                doc_id=stable_doc_id(qid, title),
                title=str(title),
                text=" ".join(" ".join(str(sentence) for sentence in sentences).split()),
            )
            for title, sentences in zip(titles, sentence_groups)
        )
        examples.append(
            HotpotExample(
                qid=qid,
                question=" ".join(str(item["question"]).split()),
                answer=str(item["answer"]),
                question_type=str(item.get("type", "unknown")),
                level=str(item.get("level", "unknown")),
                paragraphs=paragraphs,
                supporting_facts=tuple(
                    (str(title), int(sent_id))
                    for title, sent_id in zip(support["title"], support["sent_id"])
                ),
            )
        )
    return examples


def choose_examples(
    examples: list[HotpotExample],
    max_examples: int,
    seed: int,
) -> list[HotpotExample]:
    rng = random.Random(seed)
    chosen = list(examples)
    rng.shuffle(chosen)
    return chosen[: min(max_examples, len(chosen))]
