from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from cortiqo_qa.data import HotpotExample


@dataclass(frozen=True)
class RetrievalResult:
    qid: str
    question: str
    answer: str
    question_type: str
    level: str
    support_titles: tuple[str, ...]
    ranked_titles: tuple[str, ...]
    ranked_scores: tuple[float, ...]


def retrieve_examples(examples: list[HotpotExample]) -> list[RetrievalResult]:
    if not examples:
        raise ValueError("At least one example is required")
    return [retrieve_one(example) for example in examples]


def retrieve_one(example: HotpotExample) -> RetrievalResult:
    if not example.paragraphs:
        raise ValueError(f"Example {example.qid} has no paragraphs")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    paragraph_texts = [paragraph.text for paragraph in example.paragraphs]
    doc_matrix = vectorizer.fit_transform(paragraph_texts)
    query_matrix = vectorizer.transform([example.question])
    scores = linear_kernel(query_matrix, doc_matrix)[0]
    ordered_idx = np.argsort(-scores)
    return RetrievalResult(
        qid=example.qid,
        question=example.question,
        answer=example.answer,
        question_type=example.question_type,
        level=example.level,
        support_titles=tuple(sorted(example.supporting_titles)),
        ranked_titles=tuple(example.paragraphs[i].title for i in ordered_idx),
        ranked_scores=tuple(float(scores[i]) for i in ordered_idx),
    )
