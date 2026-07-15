# The Missing Second Hop

Track: NLP / GenAI

This take-home investigates a narrow retrieval failure in multi-hop question answering: a lexical retriever often finds one supporting page but misses the second page needed to complete the reasoning chain.

The baseline is TF-IDF over paragraph bodies. Part B changes one variable by prepending each Wikipedia title to its paragraph before vectorization. This isolates whether entity signals in titles help recover complete evidence without introducing an LLM or paid API.

Deliverables: [one-page write-up (PDF)](writeup.pdf), [Markdown source](writeup.md), and [committed experiment report](results/report.html).

## Dataset

HotpotQA is a public multi-hop QA dataset with sentence-level supporting facts. Its distractor setting provides 10 candidate Wikipedia paragraphs per question, making retrieval errors directly inspectable. The dataset is distributed under CC BY-SA 4.0.

The runner first tries the official distractor development JSON. If that host is unavailable, it downloads the equivalent Hugging Face validation parquet and verifies its SHA-256 checksum:

```text
c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6
```

Sources:

- HotpotQA official site: https://hotpotqa.github.io/
- HotpotQA paper: https://aclanthology.org/D18-1259/
- HotpotQA repository and license: https://github.com/hotpotqa/hotpot
- Hugging Face fallback: https://huggingface.co/datasets/hotpotqa/hotpot_qa

## Reproduce

Python 3.12 or newer is required. The tested dependency versions are pinned.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m cortiqo_qa.run --max-examples 1000 --seed 7 --ks 1 2 3 5 10 --output-dir reports
```

The sample is deterministic. Generated outputs include per-question measurements, failure cases, both top-k curves, a variant comparison, JSON metrics, Markdown summary, and a browser-viewable report.

## Results

The committed [results/summary.md](results/summary.md) and [results/report.html](results/report.html) were generated from 1,000 examples with seed 7.

| Variant at k=5 | Support recall | All support found | Answer-string coverage |
|---|---:|---:|---:|
| Text-only TF-IDF | 0.768 | 0.564 | 0.737 |
| Title-aware TF-IDF | 0.819 | 0.649 | 0.748 |

Paired outcomes are not uniform: 110 questions gain complete support while 25 lose it, for a net gain of 85. The improvement is concentrated in comparison questions (`+0.299`) rather than bridge questions (`+0.031`). Partial multi-hop failures fall from 407 to 340, while zero-support failures fall from 29 to 11.

| Question type at k=5 | n | Text-only all support | Title-aware all support | Delta |
|---|---:|---:|---:|---:|
| Bridge | 799 | 0.564 | 0.596 | +0.031 |
| Comparison | 201 | 0.562 | 0.861 | +0.299 |

These are retrieval measurements, not answer accuracy. Answer-string coverage only checks whether the gold answer text appears in retrieved context; the project does not claim that a downstream generator becomes more accurate.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest --cov=cortiqo_qa
python -m ruff check .
python -m mypy cortiqo_qa
python -m pip_audit -r requirements.txt
```
