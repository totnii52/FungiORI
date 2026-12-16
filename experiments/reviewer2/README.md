# Additional FungiORI analyses

The directories below contain the analysis scripts and machine-readable results. They retain the historical test windows and existing annotated yeast cohorts. The supplementary numbering follows the revision that combines the original sequence-feature panels with S7e–f. Older figures in the repository keep their original file names. The new S8–S10 directories here have a separate path.

| Question | Results and procedures | Panels | Supplementary tables |
|---|---|---|---|
| Do overlapping, matched or similar windows cross partitions? How much of each annotation is represented? | [Dependence, coverage and token checks](analysis/audit) | [S8d](S8/S8d) | S9d–e and S12e–g |
| How do internal and external cohorts differ? | [Class-conditional composition](analysis/distribution) | [S8a–c](S8) | S14 |
| How variable are the ablations across seeds? What changes after paired exclusions? | [Matched training and validation protocol](analysis/training) | S9a,b,d | S15 |
| How do matched support vector machines compare with FungiORI? | [Chromosome-test benchmark](analysis/benchmark) | [S9c](S9/S9c) | S16 |
| How does prevalence affect ranking in these candidate sets? | [Precision–recall and top-ranked windows](analysis/distribution) | [S10a–b](S10) | S17 |

The SVM comparison includes an independent retraining adaptation of iORI-Euk and a common composition baseline. The previously recorded yORIpred comparisons are labeled separately. All external species were represented in training. Ranking these predefined windows does not establish genome-wide discovery performance or functional origin activity. Model-selection decisions, seed variability, descriptive block-bootstrap intervals and sensitivity to the held-out chromosomes address different sources of uncertainty.

The starting repository revision is `a21d9dbad13aaacd9ada723e0ad91496123c460c`. The reproducibility package retains compact data, sequence digests, verification code, split identifiers and derived scores. The full genomes, third-party source archives, sequence collections, model weights, editorial correspondence and manuscript files are excluded. See the individual directories for input requirements and analysis versions.
