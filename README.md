# More Context, Less Evidence

Track: NLP / GenAI

This repo is a CortiqoLabs take-home project on failure modes in retrieval-augmented question answering. It uses HotpotQA's distractor setting to test a simple hypothesis:

> Increasing `top-k` improves evidence recall, but it also lowers evidence precision, creating noisier context for a downstream answerer.

The project intentionally keeps the baseline lightweight and reproducible. It does not require an OpenAI, Gemini, or GPU dependency.

## Dataset

HotpotQA is a public multi-hop QA dataset with sentence-level supporting facts. The official site describes the distractor setting as reading 10 paragraphs to answer a question and justify it with supporting facts. HotpotQA is distributed under CC BY-SA 4.0.

The runner first tries the official distractor dev JSON from the HotpotQA site. If that host is unavailable, it falls back to the Hugging Face parquet mirror for the same validation split.

Sources:

- HotpotQA official site: https://hotpotqa.github.io/
- HotpotQA paper: https://aclanthology.org/D18-1259/
- Hugging Face mirror: https://huggingface.co/datasets/hotpotqa/hotpot_qa

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python -m cortiqo_qa.run --max-examples 1000 --ks 1 2 3 5 10 --output-dir reports
```

Outputs:

- `reports/topk_curve.csv` - top-k support recall, precision, all-support rate, answer coverage
- `reports/failure_cases.csv` - concrete examples categorized by retrieval failure type
- `reports/topk_examples.csv` - per-question top-k measurements
- `reports/summary.md` - compact summary table
- `reports/report.html` - browser-viewable top-k curve and failure summary

## Tests

```powershell
pytest
```

## Part A

The baseline retrieves paragraphs from the 10 HotpotQA distractor candidates using TF-IDF cosine similarity. It reports whether the retrieved context contains the annotated supporting Wikipedia pages and whether the gold answer string is covered by retrieved context.

## Part B

The exploration varies `top-k` and categorizes failure cases:

- `wrong_documents` - no supporting paragraph retrieved
- `partial_multi_hop_context` - only part of the reasoning chain retrieved
- `support_without_answer_string` - annotated support retrieved, but answer string is not present in the selected context

This separates "retrieval found something topical" from "retrieval found enough evidence to answer."
