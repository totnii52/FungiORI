# Chromosome-held-out evaluation of FungiORI

This experiment evaluates GF-RC-LightConv on different chromosomes of the five species used for model development. It reuses the manuscript benchmark and fixed windows (1,000, 1,000, 200, 800 and 400 bp). Some new test loci were used during the historical random-split study. The evaluation measures chromosome transfer within this retraining run.

## Data and partitions

The training, validation and test partitions have 1,745 (874 positive), 372 (184 positive) and 677 (339 positive) windows, respectively. Each chromosome belongs to one partition within a species. Chromosomes were allocated before training using only class counts. The objective minimizes squared deviations of each class's split fractions from 0.70/0.10/0.20 with both classes required in each partition. All assignments are enumerated for species with at most eight chromosomes. Otherwise 40,000 assignments are sampled with a fixed species-specific seed (2026 + one-based species index). Ties use sorted accession order and the lexicographically first allocation among candidates.

- `chromosomes.csv` records the frozen allocation for each of the 42 species/chromosome combinations.
- `manifest.csv` gives the original and new partitions, species, window coordinates, class, sequence digest and source positive ID for each window. Coordinates are zero-based, end-exclusive. The near-origin builder retains the positive's sample ID on its negative control.
- `audit.csv` reports dependency checks. All 1,386 complete pairs stay together. The 22 singleton IDs remain on their source chromosomes. No matching origin IDs or overlapping input intervals span partitions. The historical split separated 655 complete pairs across training, validation or testing.
- The local experiment package includes the sequence-level CSVs. To reconstruct inputs from reference data, see [data availability](../../docs/data_availability.md).

## Reproduction

Run the commands below at the repository root. `ORIGINAL` is the directory immediately containing the five original GR0007000* directories. These must contain the manuscript-length CSVs under L<length>/seed2026. The split builder uses the Python standard library. Reporting requires the packages in requirements-plot.txt.

```bash
RES=results/chromosome_holdout
python scripts/build_chromosome_holdout.py "$ORIGINAL" "$RES" data/chr_holdout
DATA_ROOT=data/chr_holdout OUT_DIR=outputs_chr_holdout/seed_42 GPU=0 \
  MODEL_NAME_OR_PATH="$DNABERT2_PRETRAINED" bash scripts/run_final_rc_gatedfusion_checkpoint.sh
python scripts/report_chromosome_holdout.py "$RES" figures/S6 \
  --original-predictions results/predictions_test.csv \
  --new-predictions outputs_chr_holdout/seed_42/predictions_test.csv
cp outputs_chr_holdout/seed_42/final_metrics.json "$RES/"
python scripts/append_chromosome_supplement.py "$ORIGINAL_SUPPLEMENT_XLSX" "$RES" FungiORI-Supplementary-Tables-S9.xlsx
```

The manuscript training launcher starts with the pretrained DNABERT-2 encoder; the original fine-tuned checkpoint was not loaded. This run used Python 3.8.20, PyTorch 1.13.1+cu117, Transformers 4.29.2, a single RTX 4090 D, training seed 42, a maximum of eight epochs and early-stopping patience three. The SHA-256 of the pretrained encoder file is `7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba`. The checkpoint is selected by pooled validation ROC-AUC, and the global classification threshold by pooled validation MCC.

## Figure S6 and Table S9

**S6a.** Within-species proportions of windows assigned to each partition. Each segment is labeled with its number of windows and chromosomes. **S6b.** Test ROC-AUC and average precision of the paper's original stratified run and the chromosome-held-out retraining run. Each point represents one joint training run for that design. Split-specific probabilities are available in the corresponding results directories. The test loci and training-set compositions differ between designs. Differences are descriptive and do not isolate the effect of pair separation.

S9a reports all pooled and species-level test metrics. S9b reports overlap and pair checks, and S9c lists chromosome allocations and counts. Exact test-window probabilities with coordinates and labels are in `test_windows_scored.csv`.

The validation ROC-AUC peaked at 0.8383 in epoch 6. The validation-selected threshold was 0.260. On 677 held-out windows (339 positive), pooled ROC-AUC was 0.8706, AP was 0.8816, MCC was 0.5747, and F1 was 0.7966. The original stratified test set (563 windows) yielded ROC-AUC 0.8621 and AP 0.8779. Species-specific held-out ROC-AUC ranged from 0.7580 in *C. glabrata* to 0.9144 in *P. pastoris*. These are single-run estimates for one chromosome allocation. The checkpoint SHA-256 is `24195f379a9889fb5483ba93115771a1da1b90e863ce9b1451f8783620571dfb`.

[Panel S6a (PDF)](../../figures/S6/S6a/S6a.pdf) · [Panel S6b (PDF)](../../figures/S6/S6b/S6b.pdf) · [All test metrics](test_metrics.csv)
