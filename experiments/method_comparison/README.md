# Repeated architecture comparisons and yORIpred evaluation

This release contains 15 model/seed combinations on the original stratified partitions, overlap audits, and matched external scores for Figure S7 and Tables S10–S11. The chromosome-held-out study uses a separate split.

## Internal models

Each model uses 1,953 training, 278 validation and 563 test windows. Simple DNABERT-2 uses masked mean pooling and a shared linear head. The global-only model uses attention pooling and species-specific heads. Full FungiORI also uses reverse-complement processing and gated local features. Seeds are 42–46. Full and global seed 42 are the verified original runs. Checkpoints maximize pooled validation ROC-AUC and thresholds maximize pooled validation MCC.

The split manifest gives window identifiers, partitions, one-based row numbers within species and split, coordinates, labels and input sequence SHA-256. For reconstruction, use the repository's genome and data preparation instructions, check the sequence hashes and preserve the manifest order. The trainer expects DATA/near_only/GR.../L.../seed2026/{train,dev,test}.csv. Published data include 12,615 aligned validation and test prediction rows, 90 evaluation summaries, 60 paired contrasts, validation selections and training histories.

From this experiment directory, use the following commands. Supply the repository src directory, original data root and a compatible DNABERT-2 checkpoint when training. Repeat the first command for each model and seed. The score and figure commands work directly on the archived predictions.

    python scripts/train_comparison.py --src ../../src --data-root DATA --encoder DNABERT-2-117M --model simple --seed 42 --output out/simple/42
    python scripts/verify_results.py
    python scripts/recompute_external.py
    python scripts/plot_comparisons.py results ../../figures/S7
    python scripts/build_supplement.py S9.xlsx results S11.xlsx

## External evaluation

The public SC cohort came from the [yORIpred dataset](http://thegleelab.org/yORIpred/yORIData.html). The other cohorts use the original study's external predictions. The external results directory contains training-overlap flags, external eligibility records, 176, 330 and 40 paired predictions and associated metrics. The two SC cohorts each have 25 windows overlapping the other cohort. The original external P. pastoris and K. lactis positives all failed the 50-bp screen. C. glabrata lies outside yORIpred's species coverage.

For a fresh audit set AUDIT_DIR to a working directory containing the public training FASTAs (SC, SP, PP, KL with .txt extensions), Ind-yORIpred.txt, sacCer1.fa.gz and GCF_000002945.1_ASM294v2_genomic.fna. Its parent contains data/near_only. Set FUNGIORI_EXTERNAL_PREDICTIONS to the original external CSV. The scripts under scripts/overlap implement the filters. Run audit_windows.py, audit_public_benchmark.py, screen_paper_windows.py and paper_external_queries.py before the two select scripts. Pass the original external CSV path to screen_paper_windows.py, and both that path and AUDIT_DIR to paper_external_queries.py.

Map SC.txt, Ind-yORIpred.txt and paper_SC.fa to sacCer1, and SP.txt and paper_SP.fa to GCF_000002945.1, using minimap2 2.28 with -x sr -c -N 100 --secondary=yes. Name each PAF after its input stem. Retained queries must have a unique perfect alignment (MAPQ ≥30) and pass sequence and coordinate exclusions. The official species-specific server supplied yORIpred scores. The original frozen seed-42 checkpoint supplied FungiORI scores. The paired bootstrap uses 2,000 within-class draws of overlapping-locus groups and RNG seed 2026.

## Supplementary Figure S7 legend

**a** Pooled test ROC-AUC for three architectures. A line joins results from the same seed. **b–c** Full-minus-global differences in ROC-AUC and recall by species. Points show training seeds and diamonds show their means. Recall differences use percentage points. **d** Full-minus-yORIpred differences in ROC-AUC and paired 95% locus-bootstrap intervals on the three retained external cohorts. Positive values favor FungiORI.
