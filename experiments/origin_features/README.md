# Origin labels, sequence features and species-specific classifiers

Supplementary Figure S8a compares a species-specific logistic regression on whole-window GC with one using GC and prespecified origin-associated sequence features. Both are evaluated on held-out chromosomes. Figure S8b compares the archived species-specific and shared residual heads on the original stratified test set (seed 42). Points give paired ROC-AUC differences and bars give 95% intervals from 2,000 source-locus bootstrap draws. Positive differences favor the feature-augmented model or the species-specific head, respectively.

Table S12 records collection-level assay provenance, retained external evidence, duplicate checks and neighborhood-control overlaps. Table S13 reports feature definitions, chromosome and external results, sensitivity analyses, and the association of feature strength with head performance. A positive Brier gain means the species-specific head reduced squared probability error. High/low groups use the species validation median. The high-minus-low contrast weights the two labels equally. Blank intervals identify descriptive or insufficiently populated groups.

## Reproduce results from archived scores

The public results directory includes label audits, per-window feature and probability scores, and the summary estimates. The two panels can be regenerated without external inputs:

    python plot_s8.py results ../../figures/S8

The machine-readable sections of S12 and S13 can also be generated from these outputs:

    python prepare_tables.py results sections.json

## Re-run the full analysis

Use Python with pandas, NumPy, SciPy, scikit-learn, openpyxl and matplotlib. In the original local study layout, run `python analyze.py`. For a separate checkout, provide the original or reconstructed inputs explicitly:

    python analyze.py --inputs INPUTS --output rerun --chrom-data CHROM_DATA/near_only --original-data ORIGINAL_DATA/near_only --kl-anchors KL_ANNOTATION.csv --external CLEAN_EXTERNAL.csv --chrom-scores ../../results/chromosome_holdout/test_windows_scored.csv --head-reference ../../results/figure_source_tables/head_upstream/joint_all_species_runs.csv

Both sequence-data roots use the five species folders and train/dev/test CSV layout described in the chromosome-held-out and method-comparison releases. Preserve the original test row order. INPUTS contains the five archived DeOri BED files (GR00070001–GR00070005.bed.gz), their matching GR*.json sampling summaries, the reference FASTA header list, basic_info.xlsx, and the two seed-42 score files shared.csv and aware.csv. The script matches DeOri row IDs, chromosomes and coordinates, checks partition grouping, and checks both heads against the ten archived species AUCs. For KL_ANNOTATION.csv use the published K. lactis origin and ACS coordinates. CLEAN_EXTERNAL.csv is the original study's five-species overlap-screened external window export with sequence, label and evidence fields. Obtain third-party source collections from their providers.

The chromosome experiment has 1,745 training, 372 validation and 677 test windows. The original head comparison has 563 test windows. Each training split is used separately for feature fits and K. lactis motif estimation. Forty-seven controls intersect a full source interval; the sensitivity model excludes each affected source group before feature-model fitting. Original FungiORI predictions remain fixed in the separate test-only sensitivity check. The raw-label criteria and literature are indexed by PubMed ID in results/label_sources.csv.
