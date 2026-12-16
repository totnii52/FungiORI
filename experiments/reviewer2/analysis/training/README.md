# Matched architecture comparisons and control-exclusion refit

## Design

The original stratified study used 1,953 training, 278 validation and 563 test windows. Table S15a–c retains **all** training seeds 42–46, including runs that discriminated poorly. The validation checkpoint maximizes pooled ROC-AUC over at most eight epochs, with patience three. A single threshold per training run maximizes pooled validation Matthews correlation coefficient over 0.05–0.95 in steps of 0.005. Species-level reporting uses that threshold without recalibration. All six configurations fine-tune DNABERT-2 and use the same species-specific input lengths.

| Key | Classifier and processing | Source |
|---|---|---|
| simple | Mean pooling and a shared linear head | [Table S10 archive](../../../method_comparison/results) |
| shared | Attention pooling and one residual head | Archived seed 42 and four new fits |
| global | Attention pooling and five species-specific residual heads | Table S10 archive |
| ungated | RC LightConv followed by attention pooling and species heads, with no two-branch fusion | Archived seed 42 and four new fits |
| fixed | Two branches, constant equal weights, RC processing and species heads | Five new fits |
| full | Two branches, species-conditioned learned vector fusion, RC processing and species heads | Table S10 archive |

Global minus shared contrasts the shared and routed heads. The routed model has more classifier parameters. Full minus fixed contrasts learned and equal fusion while retaining both branches. The fixed model initializes the full architecture for consistency and bypasses the learned gate. The unused parameters receive no gradients. Full minus ungated changes the global pathway as well as fusion. None of these contrasts identifies the isolated effect of pretraining. ROC-AUC, average precision (AP), MCC and recall are fractions. SD is the sample standard deviation across training seeds. Seed variability is conditional on one split.

Panel S9a shows individual pooled ROC-AUCs and their mean ± SD. S9b shows paired seed differences as open circles, with the mean as a diamond. Vertical offsets separate seeds. Per-species and pooled scores remain separate. The first 15 runs are also documented under [method_comparison](../../../method_comparison). Shared and ungated seed 42 were retrieved from the original ablation archive. The COMPLETE marker records whether each local run was newly fitted or historical. No historical model was counted twice in a single seed summary.

## Exclusion sensitivity

Table S15d and panel S9d concern a separate chromosome-disjoint analysis. The 47 source IDs in `excluded_groups.csv` are exactly those with nonzero source BED overlap in the [negative audit](../../../origin_features/results/negative_audit.csv). The exclusion removes these controls and their paired positives before fitting or evaluation. We retain the original chromosome assignment, sequence hashes and species-specific lengths. The resulting partitions contain 1,705 training, 354 validation and 641 test windows. One new learned-gate model starts from the pretrained encoder, seed 42. The frozen chromosome model and the refit are scored on the **same retained 641** windows with their own validation-calibrated thresholds. The frozen model's 677-window result is descriptive context. The single refit cannot quantify seed-to-seed variation. Unannotated controls may still contain active origins.

S15e and S9d use 2,000 paired bootstrap replicates with seed 20261216. The 318 components join matched source pairs and windows with overlapping genomic coordinates within species. We resample whole components separately within each species and concatenate the same draws for the pooled comparison. The limits describe test-locus sampling variation conditional on both fitted models. They do not include training variation or correction for multiple comparisons.

## Reproduce

Set REPO to an absolute FungiORI checkout. Run from this directory. The reporting code uses Python 3.12, pandas, NumPy, scikit-learn and Matplotlib. It validates the identities and labels in the prediction order, evaluation counts, selected epochs, validation thresholds, original classifier scores and the frozen exclusion analysis before aggregating.

```sh
python report.py --repo "$REPO"
python plot.py --output ../..
```

For a fresh training run set ORIGINAL to the data root containing near_only/GR00070001 through GR00070005. Each species directory has L<window length>/seed2026/{train,dev,test}.csv with the original ordering, source IDs, labels and sequences. See the [split manifest](../../../method_comparison/data/split_manifest.csv), [chromosome manifest](../../../../results/chromosome_holdout/manifest.csv) and [reference sources](../../../../docs/data_availability.md). The original validation file is named dev.csv. Set ENCODER to the original local DNABERT-2-117M directory and WORK to an empty working directory. This example refits all 16 configurations including the two previously archived runs. Use an authorized GPU and keep the reruns separate from the released results.

```sh
python queue_runs.py --src "$REPO/src" --original "$ORIGINAL" --encoder "$ENCODER" --manifest "$REPO/results/chromosome_holdout/manifest.csv" --output "$WORK/runs" --workers 1
python report.py --repo "$REPO" --runs "$WORK/runs" --output "$WORK/results"
python plot.py --input "$WORK/results" --output "$WORK/figures"
```

The original run environment used Python 3.8.20, PyTorch 1.13.1+cu117, transformers 4.29.2, tokenizers 0.13.3, NumPy 1.24.3, pandas 2.0.3 and scikit-learn 1.2.2. The source trainers are in the repository's src directory. The wrapper records all arguments, uses FP16 and gradient checkpointing, and preserves validation/test row order. Hyperparameters include learning rate 2e-5, batch size 1 with four accumulation steps, weight decay 0.01 and warmup ratio 0.06. GPU arithmetic can vary between runs. Run the report on the archived scores for the exact reported statistics. Full checkpoint binaries and raw training inputs are excluded from Git.
