# Sequence composition and ranking of predefined ORI windows

These retrospective analyses reuse the final seed-42 predictions. The original stratified test set (563 windows) and the overlap-screened external set (1,131) were evaluated with the submitted checkpoint. The chromosome test set (677) used its separately trained chromosome-disjoint checkpoint. Some internal windows appear in both test designs. We analyze each species and cohort separately and make no inference from pooling the two test designs. All external species were represented in training.

## Reproduction

Run from this directory with Python 3.10 or newer. Numerical analysis needs NumPy, figures need Matplotlib, and the independent check needs scikit-learn. The archived point estimates and resampling summaries used NumPy 2.3.5. Figure export used Matplotlib 3.9.2, Arial and 400 dpi. The PDF files contain vector graphics and embedded fonts.

```sh
python analyze.py
python external_sensitivity.py
python external_sensitivity.py --check
python verify.py
python plot.py --output figures
```

The plot command creates S8/S8a, S8/S8b, S8/S8c, S10/S10a and S10/S10b under the chosen output directory, each with a PNG and PDF. Each script reads the unmodified data below by default. Use a separate destination for trial runs of analyze.py with custom draws or a different seed.

- `data/window_summary.csv` contains species, cohort, binary label, final FungiORI prediction, the features used in Table S13, and a block index local to the species and cohort. No sequence, genomic coordinates or sample identifiers are included.
- `data/legacy_checks.csv` records the original metric values used to validate the recomputation. Tables S7 and S9 provide the reference totals and point estimates for all 15 species-by-cohort groups.
- `data/provenance.json` lists input hashes and row counts. `results/run.json` records the analysis settings, input hashes for the compact files, and result row counts.

To independently rebuild the compact data from the full source archive, use a FungiORI checkout containing the method comparison, chromosome holdout and origin-feature results and provide the original external prediction export. The local external export includes third-party material and is not needed for the numerical analysis above.

```sh
python prepare_inputs.py --repository /path/to/FungiORI --external /path/to/predictions_five_species_no_internal_overlap.csv --destination rebuilt_data
python analyze.py --data rebuilt_data --results rebuilt_results
```

The preparation script verifies labels and sample order against the source files and checks that the published GC fraction for each external feature window matches the full-window fraction. Two nonidentical external controls share an identifier. Both are retained as distinct prediction rows. The script checks row order, class and GC before releasing anonymized scores.

## External class counts and sensitivity (Tables S7 and S17c)

`external_sensitivity.py` uses NumPy and scikit-learn. It checks the retained counts, positive fractions, ROC-AUC and average precision (AP) against [Table S7 metrics](../../../../results/external_validation/generalization_metrics_with_ci.csv). Run with `--check` to verify both CSVs below without writing files.

- [External class counts](results/external_class_counts.csv) report positives and controls before filtering, removed and retained. [Original counts](../../../../results/external_validation/external_original_counts.csv) come from grouping the original external audit by source and label before filtering. The script subtracts retained counts from the corresponding original counts. Percentages use retained windows within each species. To check the aggregate input against a local audit, use `python external_sensitivity.py --check --audit /path/to/internal_overlap_audit_all_samples.csv`.
- [Positive omission](results/positive_omission.csv) reports full-cohort scores and the minimum and maximum after omitting one retained positive window at a time. Each of the 177 evaluations starts from its species' full retained set, holding all controls, remaining positives and prediction scores fixed. No model is refitted. The ranges describe sensitivity to individual positives and are distinct from the bootstrap confidence intervals in S7. Removing one positive also changes prevalence, so the full-cohort AP can fall outside the omission range.

## Supplementary Table S14

| Section | File in results | Contents |
|---|---|---|
| a | composition_by_class.csv | Class-specific window counts, means, sample SDs and quartiles of GC and origin features |
| b | composition_shift.csv | External minus internal mean within label and species, interval and standardized difference |
| c | class_contrasts.csv | ORI minus control mean GC in percentage points, by cohort and species |

GC is the percentage of all input bases that are G or C, consistent with Table S13. Five external windows contain one ambiguous base each. That base remains in the denominator. The other sequence features are those used for Table S13, including peak local AT, homopolymer coverage, motif counts and best motif scores. A percentage-valued feature changes in percentage points. For each feature, the standardized change divides the mean change by the square root of the unweighted mean of the two sample variances. The K. lactis matrix score is compared across the chromosome test and external sets only. Both used the same matrix estimated on the chromosome training partition.

S8a compares mean GC in the original and external cohorts. Filled symbols indicate annotated windows and open symbols indicate controls. S8b shows the signed within-cohort mean GC difference with 95% intervals. S8c shows the empirical cumulative distributions for S. pombe, separately for annotated origins and controls. In S. pombe, the mean ORI-minus-control GC difference was −4.88 percentage points in the original test set and −0.49 points in the external cohort. These descriptive results document a shift in composition. They do not establish which features the deep model relied on or why performance changed.

## Supplementary Table S17

| Section | File in results | Contents |
|---|---|---|
| a | ranking_summary.csv | Numbers of positives and controls, both class percentages, ROC-AUC, AP, AP divided by prevalence and block counts |
| b | top_ranked.csv | Requested percentage, minimum rank, selected windows, ORI hits, precision, recall and enrichment with 95% intervals |
| c | positive_omission.csv | Full external scores and ranges after omitting one positive window at a time |
| Plot data | pr_curves.csv | Precision and recall after each distinct score threshold |

S10a shows the precision–recall curves and dashed within-cohort prevalence lines. Scores tied at a given threshold enter together. Average precision (AP) is the sum over thresholds of precision times the increase in recall. AP divided by prevalence compares this summary with a class-frequency reference. It does not estimate a hit rate at a specific cutoff.

S10b shows enrichment in the external sets at two descriptive ranking budgets. For a fraction q of 5% or 10%, the target rank is ceil(q × N). We select all scores at least as high as the score at that rank. Boundary ties expand the S. cerevisiae external lists from 22 to 23 and 44 to 45. Counts beside each point show positive hits divided by actual selected windows. Precision uses that same denominator. Recall uses all annotated positives. Enrichment is precision divided by the positive fraction in that cohort. These thresholds describe the retained sets and were not used for model selection.

The C. glabrata external cohort had AP 0.160 and prevalence 0.043. The first 24 ranked windows contained four of the ten positives, giving 3.85-fold enrichment, with a wide interval spanning one. In S. pombe the first eight windows contained seven annotated positives despite ROC-AUC 0.488 overall. K. lactis had zero hits in the first 13 windows and three positives overall. These sparse early ranks require caution. The estimates do not establish genome-wide performance or functional ORI activity.

## Resampling and interpretation

All confidence intervals in S14 and S17b are descriptive, unadjusted percentile intervals from 2,000 bootstrap replicates (NumPy default RNG seed 20261216). Within each species and cohort we join windows that overlap on the same chromosome under zero-based, end-exclusive coordinates or share an identifiable source anchor. Connections are transitive. Internal controls use their stored source ID. External controls use a matched-positive ID where available. The S. cerevisiae and S. pombe external exports lack source-pair identifiers, so only recorded coordinate overlap links their windows.

We sample blocks with replacement separately within pure-positive, pure-control and mixed strata, retaining each stratum's number of blocks. Windows in the same block are drawn together. Cohort differences compare independent external and internal draws. For each ranking replicate, we recompute prevalence, the integer rank budget, tied selections and enrichment, holding model scores fixed. A blank enrichment interval indicates coincident bootstrap percentiles. This can happen when selected windows contain no observed positives. It gives no evidence of zero uncertainty.

Intervals condition on the observed species, sources and trained checkpoints. They exclude training variation and do not correct for unrecorded dependence or for testing multiple budgets. With only three K. lactis and six P. pastoris external positives, even wide intervals may understate uncertainty. Interpret species comparisons with the class counts, assay provenance and sampling design.
