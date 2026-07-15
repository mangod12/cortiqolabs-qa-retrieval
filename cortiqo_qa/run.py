from __future__ import annotations

import argparse
from pathlib import Path

from cortiqo_qa.analysis import DEFAULT_KS, write_reports
from cortiqo_qa.data import choose_examples, load_hotpot_dev
from cortiqo_qa.retrieval import retrieve_examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HotpotQA retrieval failure analysis")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--max-examples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_examples < 1:
        raise SystemExit("--max-examples must be at least 1")
    if any(k < 1 for k in args.ks):
        raise SystemExit("--ks values must be positive integers")
    examples = choose_examples(load_hotpot_dev(args.data_dir), max_examples=args.max_examples, seed=args.seed)
    results = retrieve_examples(examples)
    title_aware_results = retrieve_examples(examples, include_titles=True)
    metrics = write_reports(
        results,
        title_aware_results,
        examples,
        args.output_dir,
        seed=args.seed,
        ks=tuple(args.ks),
    )

    print(f"examples={metrics['n_examples']}")
    print("variant k support_recall support_precision all_support answer_coverage")
    for variant, curve in (
        ("text-only", metrics["curve"]),
        ("title-aware", metrics["title_aware_curve"]),
    ):
        for row in curve:
            print(
                f"{variant} {row['k']} {row['support_recall']:.3f} "
                f"{row['support_precision']:.3f} {row['all_support_rate']:.3f} "
                f"{row['answer_coverage']:.3f}"
            )


if __name__ == "__main__":
    main()
