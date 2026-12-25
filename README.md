# FungiORI

FungiORI is a species-aware global-local deep-learning framework for identifying fungal DNA replication origins (ORIs). It combines a fully fine-tuned DNABERT-2 encoder, attention pooling, a reverse-complement-aware lightweight convolutional branch, species-conditioned gated fusion, and jointly trained species-specific classification heads.

This repository is the curated, manuscript-aligned code release for:

> **FungiORI: identifying fungal origins of replication through species-aware global-local representation learning**

Manuscript authors: Feitong Hong, Qiuming Chen, Zitong He, Shutong Liu, Haoyue Lu, Hao Lin, and Hao Lyu.

The software contributors are credited separately in [CITATION.cff](CITATION.cff).

## Release status

The repository contains the analysis code, final configuration, compact figure-source tables, final seed-42 predictions, and publication figures that can be shared safely through Git. Raw/derived sequence datasets and the 480 MB model checkpoint are intentionally not committed; see [Data and model availability](docs/data_availability.md).

## Reading the results

- The original **seed-42 run** achieved pooled test ROC-AUC 0.8621, AP 0.8779 and MCC 0.6123. Across seeds 42–46 on the same partitions, mean pooled ROC-AUC was 0.861 (sample SD 0.008). The chromosome-held-out analysis used one separate refit.
- External validation sample sizes are small for several species. External and randomly stratified internal results must remain clearly separated.

## Final model

The final configuration is `joint_species_head_gatedfusion_rc_lightconv`. Forward and reverse-complement sequences pass separately through the complete model, and their logits are averaged. The species-specific nucleotide windows used by the final checkpoint are:

| DeOri ID | Species | Window (bp) |
|---|---|---:|
| GR00070001 | *Pichia pastoris* | 1000 |
| GR00070002 | *Saccharomyces cerevisiae* | 1000 |
| GR00070003 | *Candida glabrata* | 200 |
| GR00070004 | *Schizosaccharomyces pombe* | 800 |
| GR00070005 | *Kluyveromyces lactis* | 400 |

These values are encoded in [`src/train_dnabert2_joint_species_aware.py`](src/train_dnabert2_joint_species_aware.py) and recorded in [`configs/final_model.yaml`](configs/final_model.yaml). An older local file named `final_species_lengths_v2.json` was not used by the final checkpoint and is deliberately excluded.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Dataset construction, baseline training, joint species-aware training, and model components |
| `scripts/` | Reproducible training launchers, ablations, threshold analysis, external evaluation, and plotting |
| `configs/` | Portable data-preparation templates and the canonical final-model configuration |
| `results/` | Compact final predictions, metrics, and figure-source tables |
| `figures/` | Figure S1c, S4c–d, S6 and S7 outputs, plus legacy exports |
| `docs/` | Data/model availability, figure-code mapping, curation notes, and release guidance |
| `tests/` | Release-integrity tests that do not require a GPU |

## Installation

Python 3.10 or newer is recommended. Create the environment with Conda/Mamba:

```bash
conda env create -f environment.yml
conda activate fungiori
```

For CUDA training, install the PyTorch build matching the local CUDA driver by following the official PyTorch selector, then install the remaining packages from `requirements.txt`. CD-HIT is optional and is required only when sequence-redundancy filtering is enabled.

## Quick reproducibility check

The Figure S4c–d panels (legacy filenames Figure4C and Figure4D) can be regenerated from the committed validation and test predictions without a GPU:

```bash
python scripts/plot_figure4_final_gf_rc_lightconv_thresholds.py \
  --results-dir results \
  --out-dir figures/figure4_final
```

To reproduce the five window curves and the two study comparisons without model weights, install `requirements-plot.txt` and run from the repository root:

```bash
python scripts/plot_model0_custom_window_auc_lines.py --overview-only --output_dir figures/reproduced/S1c
python experiments/method_comparison/scripts/plot_comparisons.py experiments/method_comparison/results figures/reproduced/S7
```

[Figure S1c](figures/S1/S1c/All_species_AUC_window_scan_overview.pdf) uses all 44 recorded candidate lengths. Stars identify the configured inputs. [Figure S7d](figures/S7/S7d/S7d.pdf) covers the two study cohorts. On the [published S. cerevisiae benchmark](experiments/reviewer2/analysis/benchmark/results/S16e.csv), yORIpred achieved 0.815 versus 0.628 for FungiORI (ROC-AUC). We report this additional comparison separately because 25 of its 176 windows overlap the study cohort.

Run the lightweight release tests with:

```bash
python -m unittest discover -s tests -v
```

Additional commands and their required inputs are documented in [Reproducibility guide](docs/reproducibility.md). The exact evidence chain for each manuscript figure is listed in [Figure-code map](docs/figure_code_map.csv).

## Training the final architecture

After placing the reconstructed benchmark at `data/internal_benchmark_near_only` (or setting `DATA_ROOT`), run:

```bash
MODEL_NAME_OR_PATH=zhihan1996/DNABERT-2-117M \
DATA_ROOT=data/internal_benchmark_near_only \
bash scripts/run_final_rc_gatedfusion_checkpoint.sh
```

The training launcher records the seed and complete architecture in the output directory. The historical checkpoint used for the manuscript has SHA-256:

```text
739b5c6b6373b0dcec3840b6e8101461eaf0e65a0189b0091b6102799228b5b6
```

## Data, code, and citation

The [additional comparison and robustness analyses](experiments/reviewer2/README.md) include partition, annotation and tokenization audits, distribution shifts, matched architecture training, chromosome-held-out SVM comparisons, and precision–recall analyses. The revised figure sequence combines the two earlier origin-feature panels with S7, so the new S8–S10 panels have their own directory. The original paths below remain available for earlier versions.

The [chromosome-held-out experiment](results/chromosome_holdout/README.md) provides
the split manifest, dependency checks, training and evaluation instructions, and
per-species results for Supplementary Figure S6 and Table S9.

The [five-seed method comparison](experiments/method_comparison/README.md) includes the original-partition manifest, validation and test predictions, overlap audits and paired external evaluations for [Supplementary Figure S7](figures/S7) and Tables S10–S11.

The [origin-label and sequence-feature analysis](experiments/origin_features/README.md) includes per-locus provenance checks, feature-model test scores, paired classifier predictions and the source tables for [Supplementary Figure S7e–f](figures/S7) and Tables S12–S13. The [architecture validation results](results/figure_source_tables/architecture_validation_by_run.csv) provide the per-species pooling records and pooled joint-run metrics for the validation columns in Table S4.

- See [third-party downloads and versions](docs/data_availability.md) for the five DeOri collections, genome FASTAs, external studies, OriDB exports, encoder and comparator files.
- Use the [manifest verification instructions](docs/reproducibility.md#verify-the-archived-partitions) to check all 2,794 internal sequences against the public references.
- The [availability statement](docs/manuscript_availability_statements.md) identifies the analysis snapshot and the material excluded from Git. Citation metadata are in [CITATION.cff](CITATION.cff).

## License

No software license has yet been selected by the copyright holders. Until a `LICENSE` file is added, normal copyright restrictions apply. An OSI-approved license should be selected before the formal archival release.
