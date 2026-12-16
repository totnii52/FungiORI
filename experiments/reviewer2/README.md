# Additional FungiORI analyses

The directories below contain the analysis scripts and machine-readable results. They retain the historical test windows and existing annotated yeast cohorts. The supplementary numbering follows the revision that combines the original sequence-feature panels with S7e–f. Older figures in the repository keep their original file names. The new S8–S10 directories here have a separate path.

| Question | Results and procedures | Panels | Supplementary tables |
|---|---|---|---|
| Do overlapping, matched or similar windows cross partitions? How much of each annotation is represented? | [Dependence, coverage and token checks](analysis/audit) | [S8d](S8/S8d) | S9d–e and S12e–g |
| How do internal and external cohorts differ? | [Class-conditional composition](analysis/distribution) | [S8a–c](S8) | S14 |
| How variable are the ablations across seeds? What changes after paired exclusions? | [Matched training and validation protocol](analysis/training) | [S9a](S9/S9a), [S9b](S9/S9b), [S9d](S9/S9d) | S15 |
| How do matched support vector machines compare with FungiORI? | [Chromosome-test benchmark](analysis/benchmark) | [S9c](S9/S9c) | S16 |
| How does prevalence affect ranking in these candidate sets? | [Precision–recall and top-ranked windows](analysis/distribution) | [S10a–b](S10) | S17 |

The SVM comparison includes an independent retraining adaptation of iORI-Euk and a common composition baseline. The previously recorded yORIpred comparisons are labeled separately. All external species were represented in training. Ranking these predefined windows does not establish genome-wide discovery performance or functional origin activity. Model-selection decisions, seed variability, descriptive block-bootstrap intervals and sensitivity to the held-out chromosomes address different sources of uncertainty.

The starting repository revision is `a21d9dbad13aaacd9ada723e0ad91496123c460c`. The reproducibility package retains compact data, sequence digests, verification code, split identifiers and derived scores. The full genomes, third-party source archives, sequence collections, model weights, editorial correspondence and manuscript files are excluded. See the individual directories for input requirements and analysis versions.

## Training results

The [run-level table](analysis/training/results/S15c_runs.csv) includes six configurations and five matched seeds on the original split, with per-species estimates. Fifteen earlier runs are linked from Table S10, two seed-42 ablations are historical, and thirteen ablations are new. A separate fourteenth new fit tests the paired exclusion procedure on the chromosome split.

On 563 original test windows, full FungiORI reached mean ROC-AUC 0.8608 (sample SD 0.0076). The [paired difference](analysis/training/results/S15b_paired.csv) versus fixed equal fusion averaged +0.0107 and was positive for all five pooled comparisons. The corresponding mean recall difference was −0.0113. The ROC-AUC difference was positive for two of five S. cerevisiae runs. Species-specific global heads exceeded the shared head in two of five pooled runs. Two global-only runs approached chance discrimination and remain in the estimates.

After excluding 47 ambiguous controls and their partners, the [single refit](analysis/training/results/S15d_sensitivity.csv) produced ROC-AUC 0.8654 versus 0.8760 for the original chromosome-trained model evaluated on the same 641 windows. The [paired 95% interval](analysis/training/results/S15e_exclusion_differences.csv) for the difference was −0.0327 to +0.0109. Recall declined from 0.8380 to 0.7601 at the two validation-calibrated thresholds.
