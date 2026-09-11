# Reproducibility guide

## 1. Lightweight verification

Create the environment and run:

```bash
python -m unittest discover -s tests -v
python scripts/plot_figure4_final_gf_rc_lightconv_thresholds.py \
  --results-dir results \
  --out-dir figures/reproduced/figure4
```

The script recalculates species thresholds on the validation set and applies them unchanged to the held-out test set. Expected thresholds are 0.72, 0.92, 0.80, 0.895, and 0.05 for GR00070001-GR00070005, respectively.

## 2. Figure-source tables

Compact upstream tables are under `results/figure_source_tables`. Two manuscript panels can be regenerated directly:

```bash
python scripts/plot_model1_pooling_metric_portrait.py
python scripts/plot_joint_species_head_clear.py
```

These release versions fail when their required CSV is absent; they do not substitute hard-coded values.

## 3. Reconstructing the benchmark

Obtain DeOri/OriDB records and the reference assemblies listed in `data_availability.md`. Copy `configs/genome_map.template.json` to a local, ignored file and replace every placeholder with an absolute FASTA path. Use `src/prepare_dataset.py` and `src/stage2_build_neg_strategy_dataset.py` to normalize coordinates, extract windows, generate proximity-controlled negatives, match GC content, reduce redundancy, and create species/label-stratified partitions.

The final selected windows are 1000/1000/200/800/400 bp for GR00070001-GR00070005. Do not use the historical 700/1000/500/2200/400 bp file that existed in the development workspace; it was not read by the final run.

The historical all-in-one length-scan driver was not released because it depended on a missing generic trainer. Use `src/train_model0_dnabert2_full_eval.py` for each species/window combination and use `results/figure_source_tables/window_scan/selected_best_windows_by_val_auc.csv` to verify the manuscript selections.

## 4. Training

With the reconstructed data in place:

```bash
MODEL_NAME_OR_PATH=zhihan1996/DNABERT-2-117M \
DATA_ROOT=data/internal_benchmark_near_only \
GPU=0 \
bash scripts/run_final_rc_gatedfusion_checkpoint.sh
```

GPU memory requirements depend on driver, CUDA/PyTorch build, sequence lengths, and whether gradient checkpointing is enabled. The launcher's defaults reproduce the recorded seed-42 architecture but do not guarantee bitwise-identical floating-point results across GPU platforms.

## 5. Interpretation constraints

- Figure 3A averages available species records for each pooling configuration.
- Figure 3B-4B report pooled metrics from a single joint training run (`n_runs=1`), not species-level multi-run means.
- The final model also has one recorded seed (42).
- Figure 4C-D must use the `figures/figure4_final` replacements, not the legacy non-gated RC-LightConv threshold panels.
- External validation is distinct from the randomly stratified internal test set and has limited positive sample sizes for several species.
