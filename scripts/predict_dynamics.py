"""
Compute Subtask 1b (Sense Dynamics) word change scores and write the submission.

This standalone script reads dated usages and produces per-language ranked
semantic change scores from consecutive-period Jensen-Shannon divergences.
You can either pass an existing Subtask 1a submission via --assignments
(fast, no embeddings or clustering needed) or let the script induce senses
from --cache (or directly from the encoder) first.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semeval_dwsi.config import ConfigError, load_config
from semeval_dwsi.data.load import UsageFileError, load_usages
from semeval_dwsi.data.targets import TargetSpanError
from semeval_dwsi.embeddings.cache import CacheError, save_cache
from semeval_dwsi.pipeline.run import (
    assignments_from_submission,
    load_vectors,
    predict_dynamics,
    prepare_usages,
    run_prediction,
)
from semeval_dwsi.submission.write import (
    format_dynamics_summary,
    read_submission,
    write_dynamics_submission,
    write_official_subtask1_zip,
    write_submission,
)


def main(argv: list[str] | None = None) -> int:
    """
    Compute Subtask 1b word change scores and write the ranked TSV.

    Inputs:
        argv: Command-line arguments, or None to read sys.argv.

    Outputs:
        Zero when the dynamics submission is written. One on invalid input,
        config, cache, or assignment mismatch.
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Predict Subtask 1b sense dynamics (consecutive-period JSD)."
    )
    parser.add_argument(
        "--usages", required=True, type=Path, help="Usage file or directory."
    )
    parser.add_argument(
        "--config", required=True, type=Path, help="Experiment YAML."
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Destination Subtask 1b TSV."
    )
    parser.add_argument(
        "--assignments",
        default=None,
        type=Path,
        help="Existing Subtask 1a submission TSV. Skips encoding and clustering.",
    )
    parser.add_argument(
        "--cache",
        default=None,
        type=Path,
        help="Existing .npz embedding cache (used when --assignments is omitted).",
    )
    parser.add_argument(
        "--save-cache",
        default=None,
        type=Path,
        help="Write computed embeddings to this .npz cache.",
    )
    parser.add_argument(
        "--save-assignments",
        default=None,
        type=Path,
        help="Also write the induced Subtask 1a assignments TSV.",
    )
    parser.add_argument(
        "--official-zip",
        default=None,
        type=Path,
        help="Write an official Codabench submission ZIP (<LANG>_subtask1.jsonl at root).",
    )
    parser.add_argument(
        "--include-period-jsds",
        action="store_true",
        help="Include per-period consecutive JSD values as a fourth column.",
    )
    parser.add_argument(
        "--language", default=None, help="Language used when a row has none."
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        default_language = args.language or config.default_language
        if args.assignments is not None:
            usages = load_usages(args.usages, default_language=default_language)
            rows = read_submission(args.assignments, header=config.submission_header)
            assignments = assignments_from_submission(usages, rows)
        else:
            usages = prepare_usages(
                args.usages,
                default_language=default_language,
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
            if args.save_assignments is not None:
                write_submission(
                    args.save_assignments,
                    assignments,
                    header=config.submission_header,
                )

        changes = predict_dynamics(config, usages, assignments)
        write_dynamics_submission(
            args.output,
            changes,
            header=config.submission_header,
            include_period_jsds=args.include_period_jsds,
        )
        if args.official_zip is not None:
            members = write_official_subtask1_zip(args.official_zip, assignments)
            print(f"Wrote official Codabench ZIP {args.official_zip} ({', '.join(members)}).")
    except (
        ConfigError,
        UsageFileError,
        TargetSpanError,
        CacheError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_dynamics_summary(changes))
    print(f"Wrote {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
