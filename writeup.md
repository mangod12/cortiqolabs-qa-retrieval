# Retrieval Failure Analysis on HotpotQA

**CortiqoLabs Research & Solution Development Take-Home | NLP / GenAI | Anshaj Kumar**

## Problem and dataset

I chose retrieval because it is a recurring failure point in agent and search systems I have built. I used the HotpotQA distractor validation set because each question includes 10 candidate Wikipedia paragraphs and annotations for the pages needed to answer it. This made it possible to inspect whether retrieval found the full evidence chain instead of treating answer accuracy as a black box. I evaluated a deterministic sample of 1,000 examples with seed 7. The dataset is public under CC BY-SA 4.0.

## Part A: baseline

For each question, the baseline fit a TF-IDF vectorizer over the 10 paragraph bodies and ranked them by cosine similarity to the question. I measured support recall, support precision, complete-support rate, and answer-string coverage at `k = 1, 2, 3, 5, 10`. At `k=5`, the baseline retrieved every annotated supporting page for 56.4% of questions. Its dominant failure was partial multi-hop context: 407 questions included at least one supporting page but missed the complete chain, while 29 retrieved no supporting page.

## Part B: hypothesis and result

After reviewing baseline misses, I hypothesized that body-only indexing discards useful entity signals from Wikipedia titles. I changed one variable: each title was prepended to its paragraph before vectorization.

| Variant at k=5 | Support recall | Complete support | Answer-string coverage |
|---|---:|---:|---:|
| Text-only TF-IDF | 0.768 | 0.564 | 0.737 |
| Title-aware TF-IDF | 0.819 | 0.649 | 0.748 |

The title-aware variant gained complete support on 110 questions and lost it on 25, a net gain of 85. The effect was concentrated in comparison questions (`+0.299`) rather than bridge questions (`+0.031`). Partial-context failures fell from 407 to 340, and zero-support failures fell from 29 to 11.

## What failed and why

A representative miss asked which band was active longer, Spirit of the West or Big Pig. Text-only retrieval found Spirit of the West, but ranked the distractors Big Pig Jig and Big Pig Gig above the actual Big Pig page. Adding titles recovered the missing page. This explains why comparison questions benefited: both entities are often named directly. Bridge questions still require discovering the second entity from the first page, so static title matching does little to solve that step.

## Limitations and next step

This experiment measures evidence retrieval, not generated-answer EM/F1. Answer-string coverage is only a diagnostic, and the precision decline at large `k` is partly mechanical because selecting all 10 candidates includes every distractor. My next experiment would retrieve the first page, construct a second query from the entity it reveals, and test whether this improves complete-support retrieval specifically on bridge questions. I would then add a sentence selector and a fixed open-source answerer to measure whether cleaner evidence improves answer EM/F1.
