# Contributors
    Gökdeniz BAYIK | Erdoğan BULUT | Mert ÇELEBİ
    B231202063      | B221202021        | B221202024


# Progress Report: Diachronic Word Sense Induction (Subtask 1a & 1b)
SemEval-2027 Task 3, Subtask 1. Updated 13 December 2026.

## 1. Project Overview

This project addresses **SemEval-2027 Task 3, Subtask 1** (*Diachronic Word Sense Induction*) across both evaluation tracks:

- **Subtask 1a (Diachronic Sense Assignment):** Assigns each dated usage of a target word to one or more induced sense clusters without a predefined sense inventory. Evaluated with overlapping BCubed F1 (F-cubed), macro-averaged across target words per language.
- **Subtask 1b (Sense Dynamics):** Measures how each word's sense distribution evolves across ten historical time periods using consecutive-period Jensen–Shannon distance (JSD), evaluated with Spearman's rank correlation ($\rho$) against gold JSD rankings.

Both tracks share a single clustering per `(language, target)` across all ten periods so that sense identifiers remain consistent over time. Per the official `ChangeIsKey/semeval2027-task3` evaluator, both tracks are scored from the same `<LANG>_subtask1.jsonl` submission archive.

## 2. Dataset

The full benchmark covers Swedish, English, Italian, Spanish, Dutch, and Russian across ten time periods (1880–2023). All development experiments reported below were executed on the official Swedish development release (`data/raw/SV/`):

- **1,983 annotated usages** across **10 target words** (`kvinna`, `skär`, `fröken`, `dumpa`, `exportera`, `fru`, `herre`, `förort`, `suga`, `motiv`).
- **10 explicit periods** (`1880-1883` through `1912-1915`, and `2006-2007` through `2022-2023`). Five words span all 10 periods, four appear only in the 5 modern periods (`2006–2023`), and `skär` appears only in the 5 historical periods (`1880–1915`).
- After applying the official evaluator's `min_instances >= 10` filter on consecutive gold periods, Subtask 1b evaluates **60 qualifying `(word, period_1, period_2)` transitions**.

## 3. System Evolution: Old Baseline vs. Updated System

Since the initial 1 December 2026 baseline (which only implemented Track 1a with synthetic tests), we implemented the complete Track 1b pipeline, aligned scoring and submission export with the official SemEval-2027 Task 3 evaluator, and executed a systematic geometry and clustering improvement pass on the real Swedish development set.

### Comparative Summary of Architectural & Algorithmic Changes

| Component | Old System (1 Dec 2026) | New System (13 Dec 2026) | Reason for Change & Observed Effect |
|---|---|---|---|
| **Pipeline Scope** | Track 1a only (`predict.py`, `evaluate_dev.py`). No Track 1b code. | Full Track 1a + Track 1b (`dynamics/` package, `predict_dynamics.py`, `plot_dynamics.py`, `sweep_experiments.py`). | Enables end-to-end sense dynamics computation, official scoring, and visualization. |
| **Submission Format** | Generic TSV (`usage_id\tsenses`). | TSV **plus** official Codabench ZIP (`<LANG>_subtask1.jsonl` at archive root with integer `label` lists). | Matches `ChangeIsKey/semeval2027-task3` `evaluation.py` with zero format errors. |
| **Track 1b Evaluation** | Unimplemented (planned per-word mean JSD over 10 words). | Exact official evaluator (`score_dynamics_official`): unsmoothed fractional counts, `jensenshannon(..., base=2.0)` distance, `min_instances >= 10`, Spearman $\rho$ over all 60 `(word, p1, p2)` pairs; plus smoothed word-level dynamics report (`smoothing_alpha: 0.5`). | Cross-checked to 6 decimal places against official `evaluation_utils.py`. |
| **Vector Geometry (`centering`)** | `centering: true` (per-word mean subtraction before re-normalization). | **`centering: false`** (raw L2-normalized target embeddings). | Mean subtraction amplified 1880s vs. 2020s OCR/style drift in frozen `xlm-roberta-large`. Disabling it drove all top-10 sweep results. |
| **Clustering Method** | `agglomerative` (`average` linkage only). | Vectorized **signed-graph Correlation Clustering** (`cluster_method: correlation`, DWUG objective) + `knn_modularity` added alongside `agglomerative`. | Reassigns usages to maximize signed within-cluster affinity (`threshold - d_ij`), preventing single-cut chaining and boosting Track 1b $\rho$ by **+0.15** over average linkage at the same threshold. |
| **Threshold Selection** | Track 1a BCubed F1 only (`evaluate_dev.py`). | **Joint objective (`--select-by joint`, `0.5 * F1 + 0.5 * ρ`)** with fine threshold sweep. | F1-only selection picked `1.3422`, over-merging words into 1 cluster and collapsing Track 1b (`ρ = 0.1348`). Joint selection finds `0.0222` where both tracks peak together. |
| **Multi-Sense (`second_sense`)** | Implemented, untested on real data. | Benchmarked on Swedish dev across `(min_cosine, max_margin)` grids; kept `enabled: false`. | Hard correlation clustering outperformed boundary multi-sense assignment on both tracks. |
| **Automated Tests** | 31 unit tests (synthetic vectors only). | 36 core unit tests passing (including correlation clustering, k-NN modularity, Track 1b JSD/Spearman, and official ZIP roundtrip). | Full regression coverage across Track 1a and Track 1b. |

## 4. Comparative Experimental Results (Swedish Dev)

All experiments below use the **same frozen `xlm-roberta-large` (last layer, mean-pooled target subwords)** cache (`outputs/sv_dev.npz`, shape `1983 × 1024`) with zero new model downloads. Scores are computed with the official SemEval-2027 Task 3 metrics (macro BCubed F1 for Track 1a; pairwise Spearman $\rho$ over 60 consecutive period pairs for Track 1b).

### 4.1 Old Baseline vs. New System Comparison

| System Variant | `centering` | `cluster_method` | `threshold` | Official 1a BCubed F1 | Official 1b Spearman $\rho$ (60 pairs) | $p$-value | Joint (`0.5*F1 + 0.5*ρ`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **Old default** (untuned) | `true` | `agglomerative` | `0.5000` | `0.3490` | `0.4607` | `2.1e-4` | `0.4049` |
| **Old balanced cut** | `true` | `agglomerative` | `0.9365` | `0.4847` | `0.4322` | `5.7e-4` | `0.4585` |
| **Old intermediate cut** | `true` | `agglomerative` | `1.1500` | `0.5748` | `0.2510` | `0.0530` | `0.4129` |
| **Old F1-only peak** *(over-merged)* | `true` | `agglomerative` | `1.3422` | `0.7335` | `0.1348` | `0.3045` | `0.4341` |
| **New: `centering=false` + `agg_average`** | `false` | `agglomerative` | `0.0222` | `0.7223` | `0.4432` | `3.9e-4` | `0.5827` |
| **New Winner: `centering=false` + `correlation`** | **`false`** | **`correlation`** | **`0.0222`** | **`0.7267`** | **`0.5953`** | **`5.24e-7`** | **`0.6610`** |

**Net improvement over the old balanced baseline (`0.9365`):**
- **Track 1a BCubed F1:** `0.4847` → **`0.7267`** (**`+0.2420`**)
- **Track 1b Official Spearman $\rho$:** `0.4322` → **`0.5953`** (**`+0.1631`**, highly significant at $p = 5.24 \times 10^{-7}$)
- **Joint Score:** `0.4585` → **`0.6610`** (**`+0.2025`**)
- *(At the word-mean level across the 10 Swedish words, Spearman $\rho$ reaches **`0.8528`**.)*

### 4.2 Per-Word Track 1a & Track 1b Breakdown (New Winner: `correlation`, `centering=false`, `t=0.0222`)

| Target Word | Usages | Active Periods | Induced Senses | Track 1a Precision | Track 1a Recall | Track 1a BCubed F1 | Track 1b Mean JS Distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| `suga` | 129 | 5 (2006–2023) | 2 | `0.2032` | `0.6018` | `0.3039` | `0.1744` |
| `skär` | 98 | 5 (1880–1915) | 2 | `0.3887` | `0.7835` | `0.5196` | `0.1613` |
| `herre` | 283 | 10 (1880–2023) | 4 | `0.7312` | `0.6534` | `0.6901` | `0.1420` |
| `fröken` | 174 | 10 (1880–2023) | 2 | `0.7001` | `0.8436` | `0.7652` | `0.1038` |
| `fru` | 274 | 10 (1880–2023) | 4 | `0.8496` | `0.9094` | `0.8785` | `0.0822` |
| `förort` | 150 | 5 (2006–2023) | 2 | `0.7230` | `0.7851` | `0.7528` | `0.0674` |
| `motiv` | 291 | 10 (1880–2023) | 2 | `0.6436` | `0.9729` | `0.7747` | `0.0328` |
| `dumpa` | 145 | 5 (2006–2023) | 1 | `0.7648` | `0.9547` | `0.8492` | `0.0000` |
| `exportera` | 149 | 5 (2006–2023) | 1 | `0.8978` | `1.0000` | `0.9461` | `0.0000` |
| `kvinna` | 290 | 10 (1880–2023) | 1 | `0.6485` | `0.9999` | `0.7867` | `0.0000` |
| **Macro Average** | **1,983** | — | — | **`0.6551`** | **`0.8504`** | **`0.7267`** | **Official $\rho = 0.5953$** |

Linguistically, the winning model recovers the expected diachronic behavior: polysemous and shifting words (`suga`, `skär`, `herre`, `fröken`, `fru`) split into 2–4 senses and rank highest in semantic change, while stable words (`kvinna`, `exportera`, `dumpa`) remain single-sense with zero drift.

### 4.3 Generated Visualizations

Three diagnostic figures were generated from the real Swedish dev data using `scripts/plot_dynamics.py`:

1. **[threshold_tradeoff.png](figures/threshold_tradeoff.png)** — Track 1a BCubed F1 vs. Track 1b Spearman $\rho$ across distance thresholds, showing why joint selection (`t = 0.0222`) avoids the over-merging collapse.
2. **[pred_vs_gold_ranking.png](figures/pred_vs_gold_ranking.png)** — Predicted vs. gold semantic change scores per target word with rank correlation statistics.
3. **[sense_evolution.png](figures/sense_evolution.png)** — Side-by-side Gold vs. Predicted per-period sense distributions across all ten periods for showcase words (`fröken`, `fru`, `kvinna`).

## 5. Next Steps

1. **WiC-Fine-Tuned Multilingual Backbone (`pierluigic/xl-lexeme`):** Replace frozen MLM `xlm-roberta-large` with `xl-lexeme` using `<t> ... </t>` target markers, which is trained specifically for Word-in-Context sense similarity and expected to further improve polysemous words such as `suga` and `skär`.
2. **Layer Comparison & Representation Fusion:** Compare `layer: mean_last_4` and middle layers (18–20) against `layer: last`, and evaluate concatenating normalized `xl-lexeme` + `xlm-roberta-large` vectors.
3. **Multilingual Test Submission:** Apply the frozen development-selected pipeline to all six competition languages (`SV`, `EN`, `IT`, `ES`, `NL`, `RU`) and export the final Codabench archive via `scripts/predict_dynamics.py --official-zip`.

## References

Amigó, E., Gonzalo, J., Artiles, J., and Verdejo, F. (2009). A comparison of extrinsic clustering evaluation metrics based on formal constraints. *Information Retrieval*, 12(4), 461–486.

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., and Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. *Proceedings of ACL*, 8440–8451.

Tahmasebi, N., Cassotti, P., Morger, F., Siciliani, L., Calò, E., Mosteiro, P., De Pascale, S., and Fedorova, M. (2026). SemEval-2027 Task 3: Semantic change across multiple time periods. https://www.changeiskey.org/event/2027-semeval/
