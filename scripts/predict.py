"""
Induce senses and write the Subtask 1a submission.

Track 1b is not produced. The submission assigns each usage to one sense,
or to two when the config enables the boundary rule. Sense ids are
arbitrary and restart for every target word.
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
from semeval_dwsi.embeddings.cache import CacheError, save_cache
from semeval_dwsi.pipeline.run import load_vectors, prepare_usages, run_prediction
from semeval_dwsi.submission.write import format_assignment_summary, write_submission


def main(argv: list[str] | None = None) -> int:
    """
    Cluster usages and write the sense file.

    Inputs:
        argv: Command-line arguments, or None to read the process arguments.

    Outputs:
        Zero when the submission is written. One when the input or the
        cache cannot be used.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Predict Subtask 1a sense assignments.")
    parser.add_argument("--usages", required=True, type=Path, help="Usage file or directory.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML.")
    parser.add_argument("--output", required=True, type=Path, help="Submission TSV.")
    parser.add_argument("--cache", default=None, type=Path, help="Existing embedding cache.")
    parser.add_argument("--save-cache", default=None, type=Path, help="Write vectors while predicting.")
    parser.add_argument("--language", default=None, help="Language used when a row has none.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        usages = prepare_usages(
            args.usages,
            default_language=args.language or config.default_language,
            gold_path=None,
            skip_unaligned=config.skip_unaligned,
        )
        vectors = load_vectors(usages, config.encoder, args.cache)
        if args.save_cache is not None and args.cache is None:
            save_cache(
                args.save_cache,
                [usage.usage_id for usage in usages],
                vectors,
                config.encoder.signature(),
            )
        assignments = run_prediction(config, usages, vectors)
        write_submission(args.output, assignments, header=config.submission_header)
    except (ConfigError, UsageFileError, TargetSpanError, CacheError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_assignment_summary(assignments))
    print(f"Wrote {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
