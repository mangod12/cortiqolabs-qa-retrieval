# Run Summary

Examples: 1000

## Retrieval Variant Comparison

| k | text-only all support | title-aware all support | delta | text-only answer coverage | title-aware answer coverage |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.000 | 0.000 | +0.000 | 0.374 | 0.380 |
| 2 | 0.255 | 0.341 | +0.086 | 0.558 | 0.586 |
| 3 | 0.399 | 0.496 | +0.097 | 0.637 | 0.670 |
| 5 | 0.564 | 0.649 | +0.085 | 0.737 | 0.748 |
| 10 | 1.000 | 1.000 | +0.000 | 0.976 | 0.976 |

Paired changes at k=5: 110 gained complete support; 25 lost it.

## Complete Support by Question Type

| type | n | text-only | title-aware | delta |
|---|---:|---:|---:|---:|
| bridge | 799 | 0.564 | 0.596 | +0.031 |
| comparison | 201 | 0.562 | 0.861 | +0.299 |

## Text-only Failure Counts at k=5

- partial_multi_hop_context: 407
- wrong_documents: 29
- support_without_answer_string: 17

## Title-aware Failure Counts at k=5

- partial_multi_hop_context: 340
- support_without_answer_string: 24
- wrong_documents: 11
