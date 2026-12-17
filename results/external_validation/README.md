# Five-species external validation after internal-overlap audit

This directory combines the species-aware predictions from the two-species and
three-species evaluations into one ROC figure. Original prediction and result
files are preserved in their existing directories.

## Source data and code

- `external_validation_dataset/external_ori_binary.csv` was prepared from the
  S. cerevisiae and S. pombe archives by `scripts/prepare_external_ori_binary.py`.
- `external_validation_three_species_dataset/external_ori_three_species.csv`
  was prepared from the P. pastoris spreadsheet, C. glabrata PDF, K. lactis CSV,
  and matching reference FASTA files by `scripts/prepare_external_three_species_v2.py`.
- Predictions were generated with the species-aware evaluators
  `scripts/evaluate_external_ori_species_aware.py` and
  `scripts/evaluate_external_ori_five_species.py` using
  `outputs_final_rc_gatedfusion_checkpoint/seed_42/best_model.pt`.
- The internal comparison data are the exact train, validation, and test files
  loaded by the model from
  `outputs_stage2_dnabert2_baseline_custom_windows/data/near_only`.

## Audit and removal rules

An external sample is removed when any same-species internal sample satisfies at
least one rule: overlapping genomic windows after chromosome normalization; an
exact forward or reverse-complement sequence match; or canonical 15-mer
containment of at least 0.80, calculated at every sequence offset.

The table below uses the [Table S7 estimates](generalization_metrics_with_ci.csv)
and 95% intervals from 3,000 class-stratified bootstrap draws. The original
audit files retain their earlier intervals. The [original class counts](external_original_counts.csv)
and the published labels and scores are sufficient to reproduce the
[counts before and after filtering](../../experiments/reviewer2/analysis/distribution/results/external_class_counts.csv)
and [sensitivity to omitting individual positives](../../experiments/reviewer2/analysis/distribution/README.md#external-class-counts-and-sensitivity-tables-s7-and-s17c).

| Species | Original | Removed | Retained | Positive | Negative | ROC-AUC | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| P. pastoris | 622 | 363 | 259 | 6 | 253 | 0.903 | 0.763-0.996 |
| S. cerevisiae | 771 | 336 | 435 | 122 | 313 | 0.808 | 0.760-0.852 |
| C. glabrata | 550 | 319 | 231 | 10 | 221 | 0.834 | 0.719-0.923 |
| S. pombe | 96 | 19 | 77 | 36 | 41 | 0.488 | 0.349-0.624 |
| K. lactis | 296 | 167 | 129 | 3 | 126 | 0.595 | 0.415-0.786 |

The cleaned P. pastoris, C. glabrata, and K. lactis sets retain only 6, 10, and
3 positive samples, respectively. Their ROC estimates therefore have substantial
uncertainty and should not be presented as strong independent-generalization
evidence without collecting additional non-overlapping positives.

## Outputs of the original local audit

The following list describes the local analysis directory. The public repository
contains summary results and excludes the sample-level sequence files.

- `external_generalization_four_panel.png` and `.pdf`: manuscript-style four-panel generalization figure.
- `generalization_metrics_with_ci.csv`: ROC-AUC, AUPRC, prevalence, and bootstrap confidence intervals.
- `Figure_5_caption_and_results.txt`: proposed figure caption and concise Results text.
- `plot_external_generalization_panels.py`: reproduction code for the four-panel figure.
- `external_five_species_roc_auc.png` and `.pdf`: combined ROC figure.
- `metrics_by_species_roc_auc.csv`: ROC-AUC and stratified-bootstrap confidence intervals.
- `predictions_five_species_no_internal_overlap.csv`: retained predictions.
- `removed_internal_overlaps.csv`: removed samples and reasons.
- `internal_overlap_audit_all_samples.csv`: complete sample-level audit.
- `audit_summary.json`: machine-readable inputs, rules, and counts.

Reproduce from the project root:

```bash
python3 scripts/audit_and_plot_external_five_species.py \
  --project-root . \
  --outdir external_validation_five_species_results_clean
```
