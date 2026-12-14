"""
Generate publication-ready Subtask 1a & 1b visualizations from real data.

Produces three figures in --output-dir (default: report/figures):
  1. threshold_tradeoff.png   - Track 1a BCubed F1 vs. Track 1b Spearman rho
                                across a cosine-distance threshold sweep.
  2. pred_vs_gold_ranking.png - Predicted vs. gold semantic change scores
                                per target word at the chosen threshold.
  3. sense_evolution.png      - Per-period sense distributions over time
                                (Gold vs. Predicted) for showcase words.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semeval_dwsi.config import ConfigError, load_config
from semeval_dwsi.data.load import UsageFileError
from semeval_dwsi.data.schema import Usage
from semeval_dwsi.data.targets import TargetSpanError
from semeval_dwsi.dynamics.change import (
    WordChange,
    compute_gold_changes,
    compute_word_changes,
    rank_changes_by_language,
)
from semeval_dwsi.dynamics.distributions import (
    WordDistributions,
    build_all_distributions,
)
from semeval_dwsi.dynamics.periods import assign_periods
from semeval_dwsi.embeddings.cache import CacheError
from semeval_dwsi.metrics.bcubed import selection_score
from semeval_dwsi.metrics.dynamics import (
    dynamics_selection_score,
    score_dynamics,
    spearman_correlation,
)
from semeval_dwsi.pipeline.run import (
    ThresholdResult,
    grid_search,
    induce_assignments,
    load_vectors,
    prepare_usages,
    score_assignments,
)


def _apply_style() -> None:
    """Apply clean publication-friendly matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.dpi": 300,
        }
    )


def _pick_balanced_threshold(results: list[ThresholdResult]) -> float:
    """
    Pick the threshold maximizing the average of Track 1a F1 and Track 1b rho.
    """
    best_value = -float("inf")
    best_cut = results[0].threshold
    for item in results:
        f1 = selection_score(item.report)
        if item.dynamics_report and item.dynamics_report.per_language:
            rho = dynamics_selection_score(item.dynamics_report)
        else:
            rho = 0.0
        combined = 0.5 * (f1 + rho)
        if combined > best_value:
            best_value = combined
            best_cut = item.threshold
    return best_cut


def plot_threshold_tradeoff(
    results: list[ThresholdResult],
    selected_threshold: float,
    output_path: Path,
) -> None:
    """
    Figure 1: BCubed F1 (Track 1a) vs. Spearman rho (Track 1b) across thresholds.
    """
    ordered = sorted(results, key=lambda r: r.threshold)
    xs = [r.threshold for r in ordered]
    f1s = [selection_score(r.report) for r in ordered]
    rhos = [
        dynamics_selection_score(r.dynamics_report)
        if (r.dynamics_report and r.dynamics_report.per_language)
        else float("nan")
        for r in ordered
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(
        xs,
        f1s,
        color="#1f77b4",
        marker="o",
        linewidth=2.2,
        markersize=6,
        label="Track 1a: BCubed F1",
    )
    ax.plot(
        xs,
        rhos,
        color="#d95f02",
        marker="s",
        linestyle="--",
        linewidth=2.2,
        markersize=6,
        label="Track 1b: Spearman ρ",
    )
    ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")

    # Highlight best Spearman, best BCubed, and chosen balanced threshold using
    # span-relative offsets so annotations work at any threshold scale.
    x_span = max(max(xs) - min(xs), 1e-6)
    valid_rho_idx = [i for i, v in enumerate(rhos) if not np.isnan(v)]
    if valid_rho_idx:
        best_rho_i = max(valid_rho_idx, key=lambda i: rhos[i])
        dx = 0.14 * x_span if xs[best_rho_i] < min(xs) + 0.3 * x_span else -0.18 * x_span
        ax.annotate(
            f"Best 1b (ρ={rhos[best_rho_i]:.2f})\n@ {xs[best_rho_i]:.4f}",
            xy=(xs[best_rho_i], rhos[best_rho_i]),
            xytext=(xs[best_rho_i] + dx, min(0.95, rhos[best_rho_i] + 0.14)),
            fontsize=8.5,
            color="#a63603",
            arrowprops={"arrowstyle": "->", "color": "#a63603", "lw": 1.0},
        )
    best_f1_i = max(range(len(f1s)), key=lambda i: f1s[i])
    ax.annotate(
        f"Best 1a (F1={f1s[best_f1_i]:.2f})\nover-merged for 1b",
        xy=(xs[best_f1_i], f1s[best_f1_i]),
        xytext=(xs[best_f1_i] - 0.30 * x_span, min(0.95, f1s[best_f1_i] + 0.12)),
        fontsize=8.5,
        color="#08519c",
        arrowprops={"arrowstyle": "->", "color": "#08519c", "lw": 1.0},
    )

    ax.axvline(
        selected_threshold,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.5,
        label=f"Selected threshold ({selected_threshold:.4f})",
    )

    ax.set_title("Subtask 1a vs. Subtask 1b Tradeoff Across Distance Thresholds")
    ax.set_xlabel("Cosine-Distance Threshold (τ)")
    ax.set_ylabel("Score (BCubed F1 / Spearman ρ)")
    ax.set_ylim(-0.15, 1.08)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_pred_vs_gold_ranking(
    gold_changes: list[WordChange],
    pred_changes: list[WordChange],
    threshold: float,
    bcubed_f1: float,
    output_path: Path,
) -> None:
    """
    Figure 2: Scatter plot of Gold vs. Predicted change_score with word labels.
    """
    gold_map = {(c.language, c.target.casefold()): c for c in gold_changes}
    pred_map = {(c.language, c.target.casefold()): c for c in pred_changes}
    common = sorted(set(gold_map) & set(pred_map))

    xs = np.array([gold_map[k].change_score for k in common], dtype=float)
    ys = np.array([pred_map[k].change_score for k in common], dtype=float)
    labels = [gold_map[k].target for k in common]
    active = [gold_map[k].n_active_periods for k in common]

    rho, p_val = spearman_correlation(xs.tolist(), ys.tolist())

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    colors = ["#1f77b4" if n >= 10 else "#e67e22" for n in active]
    ax.scatter(xs, ys, c=colors, s=75, edgecolors="#222222", linewidth=0.8, zorder=3)

    # Trend line (visual guide only; evaluation metric is rank-based Spearman).
    if len(xs) >= 2 and np.std(xs) > 0:
        slope, intercept = np.polyfit(xs, ys, 1)
        x_line = np.linspace(xs.min() * 0.9, xs.max() * 1.08, 100)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="#666666",
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            zorder=2,
            label="Linear trend",
        )

    # Spread labels cleanly even when several points share y=0 (1-sense words).
    point_order = sorted(range(len(xs)), key=lambda i: (ys[i], xs[i]))
    placed: list[tuple[float, float]] = []
    x_span = max(float(xs.max() - xs.min()), 1e-6)
    y_span = max(float(ys.max() - ys.min()), 1e-6)
    candidate_offsets = [
        (7, 6),
        (7, -14),
        (-8, 12),
        (16, 18),
        (-10, -15),
        (18, -16),
        (10, 22),
        (24, 4),
    ]
    for idx in point_order:
        x, y, word = float(xs[idx]), float(ys[idx]), labels[idx]
        nearby = sum(
            1
            for px, py in placed
            if abs(x - px) / x_span < 0.20 and abs(y - py) / y_span < 0.16
        )
        dx, dy = candidate_offsets[nearby % len(candidate_offsets)]
        ha = "right" if dx < 0 else "left"
        arrow = (
            {"arrowstyle": "-", "color": "#888888", "lw": 0.6}
            if abs(dx) > 10 or abs(dy) > 10
            else None
        )
        ax.annotate(
            word,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=9.2,
            fontweight="medium",
            color="#111111",
            arrowprops=arrow,
        )
        placed.append((x, y))

    # Add generous margins so edge labels never clip.
    ax.set_xlim(xs.min() - 0.15 * x_span, xs.max() + 0.16 * x_span)
    ax.set_ylim(ys.min() - 0.15 * y_span, ys.max() + 0.14 * y_span)

    # Legend entries for 10-period vs 5-period words.
    ax.scatter([], [], c="#1f77b4", s=65, edgecolors="#222222", label="10 active periods")
    ax.scatter([], [], c="#e67e22", s=65, edgecolors="#222222", label="5 active periods")

    p_text = f"{p_val:.4f}" if p_val is not None else "na"
    ax.set_title(
        "Subtask 1b: Predicted vs. Gold Semantic Change Score\n"
        f"t = {threshold:.4f}  |  Spearman ρ = {rho:.3f} (p = {p_text})  |  "
        f"BCubed F1 = {bcubed_f1:.3f}  |  n = {len(common)}",
        fontsize=10.0,
        pad=10,
    )
    ax.set_xlabel("Gold Change Score (Mean Consecutive JSD)")
    ax.set_ylabel("Predicted Change Score (Mean Consecutive JSD)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _select_showcase_words(
    gold_changes: list[WordChange], requested: list[str] | None
) -> list[str]:
    """
    Pick 3 showcase words: 2 highest-change 10-period words + 1 most-stable
    10-period word (unless explicitly requested via --words).
    """
    if requested:
        return requested
    ranked_all = [
        item
        for items in rank_changes_by_language(gold_changes).values()
        for item in items
    ]
    full_span = [w for w in ranked_all if w.n_active_periods >= 8]
    pool = full_span if len(full_span) >= 3 else ranked_all
    if len(pool) <= 3:
        return [w.target for w in pool]
    return [pool[0].target, pool[1].target, pool[-1].target]


def _plot_single_word_area(
    ax: plt.Axes,
    dist: WordDistributions,
    title: str,
    palette: list,
) -> None:
    """Plot a stacked area chart of sense proportions across active periods."""
    active_mask = dist.period_totals > 0
    active_indices = np.where(active_mask)[0]
    if active_indices.size == 0:
        ax.set_title(f"{title} (no data)")
        return

    x = np.arange(active_indices.size)
    period_labels = [dist.periods[i] for i in active_indices]
    # Order senses by total count descending so dominant senses sit at the bottom.
    sense_order = np.argsort(-dist.counts.sum(axis=0))
    ys = [dist.distributions[active_indices, s_idx] for s_idx in sense_order]
    sense_names = [f"S{dist.senses[s_idx]}" for s_idx in sense_order]
    colors = [palette[i % len(palette)] for i in range(len(sense_order))]

    ax.stackplot(x, ys, labels=sense_names, colors=colors, alpha=0.88, edgecolor="white", linewidth=0.4)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0, max(1, len(x) - 1))
    ax.set_xticks(x)
    ax.set_xticklabels(period_labels, rotation=38, ha="right", fontsize=8)
    ax.set_ylabel("Sense Share")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=7.5,
        frameon=False,
        ncol=1,
    )


def plot_sense_evolution(
    gold_dists: list[WordDistributions],
    pred_dists: list[WordDistributions],
    gold_changes: list[WordChange],
    pred_changes: list[WordChange],
    showcase_words: list[str],
    threshold: float,
    output_path: Path,
) -> None:
    """
    Figure 3: Gold (left) vs. Predicted (right) sense distribution over time
    for selected showcase words.
    """
    gold_dist_map = {d.target.casefold(): d for d in gold_dists}
    pred_dist_map = {d.target.casefold(): d for d in pred_dists}
    gold_score_map = {c.target.casefold(): c.change_score for c in gold_changes}
    pred_score_map = {c.target.casefold(): c.change_score for c in pred_changes}

    targets = [w for w in showcase_words if w.casefold() in gold_dist_map and w.casefold() in pred_dist_map]
    if not targets:
        raise ValueError(f"None of the requested showcase words were found: {showcase_words}")

    palette = list(plt.get_cmap("tab10").colors)
    n_rows = len(targets)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12.2, 3.3 * n_rows), squeeze=False)

    for row_idx, word in enumerate(targets):
        key = word.casefold()
        g_dist = gold_dist_map[key]
        p_dist = pred_dist_map[key]
        _plot_single_word_area(
            axes[row_idx, 0],
            g_dist,
            f"Gold — '{g_dist.target}' (JSD={gold_score_map[key]:.3f})",
            palette,
        )
        _plot_single_word_area(
            axes[row_idx, 1],
            p_dist,
            f"Predicted (t={threshold:.4f}) — '{p_dist.target}' (JSD={pred_score_map[key]:.3f})",
            palette,
        )

    fig.suptitle(
        "Sense Distribution Evolution Over Time: Gold vs. Predicted",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.96, 0.97))
    fig.savefig(output_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Generate Subtask 1a/1b figures from real usages, gold labels, and embeddings."
    )
    parser.add_argument("--usages", required=True, type=Path, help="Usage file or directory.")
    parser.add_argument("--gold", required=True, type=Path, help="Gold sense labels file.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML.")
    parser.add_argument("--cache", default=None, type=Path, help="Existing .npz embedding cache.")
    parser.add_argument(
        "--output-dir",
        default=Path("report/figures"),
        type=Path,
        help="Directory where PNG figures are written.",
    )
    parser.add_argument(
        "--threshold",
        default=None,
        type=float,
        help="Operating threshold for Figures 2 & 3. Omit to auto-select best 1a+1b balance.",
    )
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=None,
        help="Thresholds for Figure 1 sweep. Default: 0.50 to 1.40 in steps of 0.05.",
    )
    parser.add_argument(
        "--words",
        nargs="*",
        default=None,
        help="Showcase target words for Figure 3 (default: top 2 changing + most stable).",
    )
    parser.add_argument("--language", default=None, help="Fallback language code.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        usages: list[Usage] = prepare_usages(
            args.usages,
            default_language=args.language or config.default_language,
            gold_path=args.gold,
            skip_unaligned=config.skip_unaligned,
        )
        vectors = load_vectors(usages, config.encoder, args.cache)
        thresholds = (
            list(args.thresholds)
            if args.thresholds
            else [round(0.50 + 0.05 * i, 4) for i in range(19)]
        )
        if args.threshold is not None and args.threshold not in thresholds:
            thresholds.append(args.threshold)

        results = grid_search(
            usages,
            vectors,
            config.clustering,
            thresholds,
            dynamics_settings=config.dynamics,
        )
        selected = (
            float(args.threshold)
            if args.threshold is not None
            else _pick_balanced_threshold(results)
        )

        # Compute assignments, distributions, and change scores at selected threshold.
        assignments = induce_assignments(
            usages, vectors, config.clustering.with_threshold(selected)
        )
        bcubed_report = score_assignments(usages, assignments)
        bcubed_f1 = selection_score(bcubed_report)

        periods = assign_periods(usages, config.dynamics)
        gold_by_id = {u.usage_id: u.gold_senses for u in usages if u.gold_senses}
        pred_by_id = {a.usage_id: a.senses for a in assignments}

        gold_dists = build_all_distributions(
            usages, gold_by_id, config.dynamics, language_periods=periods
        )
        pred_dists = build_all_distributions(
            usages, pred_by_id, config.dynamics, language_periods=periods
        )
        gold_changes = compute_gold_changes(usages, config.dynamics, language_periods=periods)
        pred_changes = compute_word_changes(
            usages, assignments, config.dynamics, language_periods=periods
        )
        dyn_report = score_dynamics(gold_changes, pred_changes)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        _apply_style()

        fig1 = args.output_dir / "threshold_tradeoff.png"
        fig2 = args.output_dir / "pred_vs_gold_ranking.png"
        fig3 = args.output_dir / "sense_evolution.png"

        plot_threshold_tradeoff(results, selected, fig1)
        plot_pred_vs_gold_ranking(gold_changes, pred_changes, selected, bcubed_f1, fig2)
        showcase = _select_showcase_words(gold_changes, args.words)
        plot_sense_evolution(
            gold_dists,
            pred_dists,
            gold_changes,
            pred_changes,
            showcase,
            selected,
            fig3,
        )
    except (ConfigError, UsageFileError, TargetSpanError, CacheError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    rho = dynamics_selection_score(dyn_report) if dyn_report.per_language else float("nan")
    print(f"Selected threshold: {selected:.4f} (BCubed F1={bcubed_f1:.4f}, Spearman rho={rho:.4f})")
    print(f"Showcase words: {', '.join(showcase)}")
    print(f"Wrote {fig1}")
    print(f"Wrote {fig2}")
    print(f"Wrote {fig3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
