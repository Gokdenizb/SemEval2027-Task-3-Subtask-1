"""
Encode usages with frozen xlm-roberta-large and store the vectors.

The cache is what predict.py and evaluate_dev.py read. Re-running this
script is required after a change of model, layer, pooling, or window.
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
from semeval_dwsi.embeddings.cache import save_cache
from semeval_dwsi.embeddings.encoder import TargetEncoder
from semeval_dwsi.pipeline.run import prepare_usages


def main(argv: list[str] | None = None) -> int:
    """
    Encode a usage file and write an .npz cache.

    Inputs:
        argv: Command-line arguments, or None to read the process arguments.

    Outputs:
        Zero when the cache is written. One when the config, the file, or
        a target span is invalid.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Encode target words with xlm-roberta-large.")
    parser.add_argument("--usages", required=True, type=Path, help="Usage file or directory.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML.")
    parser.add_argument("--output", required=True, type=Path, help="Destination .npz cache.")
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
        # TargetEncoder.encode returns one row per usage. The year is not
        # an input of that call.
        vectors = TargetEncoder(config.encoder).encode(usages)
        written = save_cache(
            args.output,
            [usage.usage_id for usage in usages],
            vectors,
            config.encoder.signature(),
        )
    except (ConfigError, UsageFileError, TargetSpanError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {written} with shape {tuple(vectors.shape)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
