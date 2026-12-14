"""
Fast cache-only experiment sweep for Subtask 1a (BCubed F1) and official
Subtask 1b (pairwise JSD Spearman rho).

Benchmarks combinations of:
  - centering (True vs. False)
  - cluster_method (agglomerative average/complete, correlation, knn_modularity)
  - min_cluster_size (2, 3, 5)
  - second_sense (False vs. True)
across adaptive cosine-distance thresholds derived from each geometry.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semeval_dwsi.config import ClusteringSettings, load_config
from semeval_dwsi.metrics.bcubed import selection_score
from semeval_dwsi.metrics.dynamics import (
    dynamics_selection_score,
    score_dynamics_official,
)
from semeval_dwsi.pipeline.run import (
    auto_thresholds,
    induce_assignments,
    load_vectors,
    prepare_usages,
    score_assignments,
)


@dataclass(frozen=True)
class ExperimentRow:
    method: str
    centering: bool
    min_cluster_size: int
    second_sense: bool
    threshold: float
    f1: float
    spearman: float
    joint: float


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Sweep geometry, clustering methods, and multi-sense calibration on cached vectors."
    )
    parser.add_argument("--usages", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--top", type=int, default=15, help="Rows to show per leaderboard.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    usages = prepare_usages(
        args.usages,
        default_language=config.default_language,
        gold_path=args.gold,
        skip_unaligned=config.skip_unaligned,
    )
    vectors = load_vectors(usages, config.encoder, args.cache)

    rows: list[ExperimentRow] = []

    # Define method variants to sweep.
    method_specs: list[tuple[str, dict]] = [
        ("agg_average", {"cluster_method": "agglomerative", "linkage": "average"}),
        ("agg_complete", {"cluster_method": "agglomerative", "linkage": "complete"}),
        ("correlation", {"cluster_method": "correlation", "linkage": "average"}),
        ("knn_mod_k10", {"cluster_method": "knn_modularity", "knn_k": 10}),
        ("knn_mod_k15", {"cluster_method": "knn_modularity", "knn_k": 15}),
        ("knn_mod_k25", {"cluster_method": "knn_modularity", "knn_k": 25}),
    ]

    for centering in (True, False):
        base_for_grid = replace(config.clustering, centering=centering)
        thresholds = auto_thresholds(usages, vectors, base_for_grid)
        # Add fine upper/lower endpoints so we don't miss optimal cuts.
        if thresholds:
            lo, hi = min(thresholds), max(thresholds)
            extra = [round(lo * 0.75, 6), round(min(1.95, hi * 1.15), 6)]
            thresholds = sorted(set(thresholds + extra))

        for method_name, overrides in method_specs:
            for min_size in (2, 4):
                # knn_modularity is mostly governed by k; test fewer thresholds to stay fast.
                cuts = (
                    [thresholds[len(thresholds) // 2], thresholds[-1], 2.0]
                    if method_name.startswith("knn_mod")
                    else thresholds
                )
                for cut in cuts:
                    settings: ClusteringSettings = replace(
                        config.clustering,
                        centering=centering,
                        min_cluster_size=min_size,
                        distance_threshold=float(cut),
                        second_sense_enabled=False,
                        **overrides,
                    )
                    assignments = induce_assignments(usages, vectors, settings)
                    f1 = selection_score(score_assignments(usages, assignments))
                    dyn = score_dynamics_official(usages, assignments)
                    rho = dynamics_selection_score(dyn) if dyn.per_language else 0.0
                    rows.append(
                        ExperimentRow(
                            method=method_name,
                            centering=centering,
                            min_cluster_size=min_size,
                            second_sense=False,
                            threshold=float(cut),
                            f1=f1,
                            spearman=rho,
                            joint=0.5 * (f1 + rho),
                        )
                    )

    # Also test second_sense=True on the top 5 joint configurations.
    top_for_multi = sorted(rows, key=lambda r: r.joint, reverse=True)[:5]
    spec_map = dict(method_specs)
    for base in top_for_multi:
        for min_cos, max_margin in ((0.40, 0.05), (0.55, 0.05), (0.55, 0.10)):
            settings = replace(
                config.clustering,
                centering=base.centering,
                min_cluster_size=base.min_cluster_size,
                distance_threshold=base.threshold,
                second_sense_enabled=True,
                second_sense_min_cosine=min_cos,
                second_sense_max_margin=max_margin,
                **spec_map[base.method],
            )
            assignments = induce_assignments(usages, vectors, settings)
            f1 = selection_score(score_assignments(usages, assignments))
            dyn = score_dynamics_official(usages, assignments)
            rho = dynamics_selection_score(dyn) if dyn.per_language else 0.0
            rows.append(
                ExperimentRow(
                    method=f"{base.method}+2nd({min_cos},{max_margin})",
                    centering=base.centering,
                    min_cluster_size=base.min_cluster_size,
                    second_sense=True,
                    threshold=base.threshold,
                    f1=f1,
                    spearman=rho,
                    joint=0.5 * (f1 + rho),
                )
            )

    def _print_table(title: str, items: list[ExperimentRow]) -> None:
        print(f"\n=== {title} ===")
        print("rank\tmethod\tcenter\tmin_sz\tthresh\tF1_1a\trho_1b\tjoint")
        for idx, r in enumerate(items[: args.top], start=1):
            print(
                f"{idx}\t{r.method}\t{r.centering}\t{r.min_cluster_size}\t"
                f"{r.threshold:.4f}\t{r.f1:.4f}\t{r.spearman:.4f}\t{r.joint:.4f}"
            )

    _print_table("Top by Joint Score (0.5*F1 + 0.5*Spearman)", sorted(rows, key=lambda r: r.joint, reverse=True))
    _print_table("Top by Official Subtask 1b Spearman rho", sorted(rows, key=lambda r: r.spearman, reverse=True))
    _print_table("Top by Official Subtask 1a BCubed F1", sorted(rows, key=lambda r: r.f1, reverse=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
