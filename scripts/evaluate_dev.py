"""
Choose a cosine-distance cut from labeled development usages.

The script reports BCubed F1 for Subtask 1a. It does not rank semantic
change. Run it only on usages whose gold senses are development labels.
The chosen threshold should be copied into the config before prediction.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semeval_dwsi.config import ConfigError, load_config
from semeval_dwsi.data.load import UsageFileError
from semeval_dwsi.data.targets import TargetSpanError
from semeval_dwsi.embeddings.cache import CacheError
from semeval_dwsi.metrics.bcubed import format_score_report, selection_score
from semeval_dwsi.pipeline.run import (
    auto_thresholds,
    best_threshold,
    grid_search,
    load_vectors,
    prepare_usages,
)


def main(argv: list[str] | None = None) -> int:
    """
    Grid the distance threshold and print BCubed scores.

    Inputs:
        argv: Command-line arguments, or None to read the process arguments.

    Outputs:
        Zero when at least one threshold was scored. One when the files,
        the cache, or the labels cannot support a score.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Score Subtask 1a on labeled development usages.")
    parser.add_argument("--usages", required=True, type=Path, help="Usage file or directory.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML.")
    parser.add_argument("--cache", default=None, type=Path, help="Existing embedding cache.")
    parser.add_argument("--gold", default=None, type=Path, help="Adjudicated labels, if separate.")
    parser.add_argument("--language", default=None, help="Language used when a row has none.")
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=None,
        help="Cosine-distance cuts. Omit to derive cuts from pairwise distances.",
    )
    parser.add_argument("--details", action="store_true", help="Print the per-word table for the best cut.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        usages = prepare_usages(
            args.usages,
            default_language=args.language or config.default_language,
            gold_path=args.gold,
            skip_unaligned=config.skip_unaligned,
        )
        labeled = sum(1 for usage in usages if usage.gold_senses)
        if labeled < 2:
            raise UsageFileError(
                "Scoring needs gold senses on at least two usages. "
                "Pass --gold when the labels live in a separate file."
            )
        vectors = load_vectors(usages, config.encoder, args.cache)
        if args.thresholds:
            thresholds = list(args.thresholds)
        else:
            thresholds = auto_thresholds(usages, vectors, config.clustering)
        configured = config.clustering.distance_threshold
        if configured not in thresholds:
            thresholds.append(configured)
        results = grid_search(usages, vectors, config.clustering, thresholds)
        chosen = best_threshold(results)
    except (
        ConfigError,
        UsageFileError,
        TargetSpanError,
        CacheError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("threshold\tselection_f1")
    for result in results:
        score = selection_score(result.report)
        languages = " ".join(
            f"{language}={value:.4f}" for language, value in result.report.per_language.items()
        )
        print(f"{result.threshold:.6f}\t{score:.4f}\t{languages}")
    print(
        f"Best distance_threshold={chosen.threshold:.6f} "
        f"with selection F1 {selection_score(chosen.report):.4f}."
    )
    print("Copy that value into distance_threshold. This selection used the labeled usages only.")
    if args.details:
        print(format_score_report(chosen.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
