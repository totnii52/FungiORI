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

Start with the [versioned assemblies and DeOri collections](data_availability.md#internal-benchmark). OriDB is used for external evaluation only.

### Verify the archived partitions

The [original manifest](../experiments/method_comparison/data/split_manifest.csv) gives each within-species row index, split, label, chromosome, start, end and SHA-256. Use zero-based, half-open coordinates. The [chromosome manifest](../results/chromosome_holdout/manifest.csv) records the same 2,794 windows with both split assignments. The original manifest uses `val` for validation. The chromosome manifest and training filenames use `dev`.

To check the uncompressed FASTAs, run the following Python code from the repository root after filling a local copy of [the genome map](../configs/genome_map.template.json). Change the JSON path to your copy. The check uses only the Python standard library and reports mismatches without exporting sequence data.

```python
from collections import Counter
import csv, hashlib, json
from pathlib import Path

paths = json.loads(Path("../genome_map.json").read_text(encoding="utf-8"))
with open("results/chromosome_holdout/manifest.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 2794
for species in sorted({r["species"] for r in rows}):
    seqs = {}
    with open(paths[species], "rb") as fasta:
        for line in fasta:
            if line.startswith(b">"):
                key = line[1:].split()[0].decode()
                assert key not in seqs, key
                seqs[key] = bytearray()
            elif line.strip():
                seqs[key].extend(line.strip().upper())
    subset = [r for r in rows if r["species"] == species]
    for r in subset:
        start, end = int(r["start"]), int(r["end"])
        window = seqs[r["chromosome"]][start:end]
        assert len(window) == int(r["window_bp"])
        assert hashlib.sha256(window).hexdigest() == r["sequence_sha256"], r["origin_id"]
    print(species, len(subset), "verified")
print(Counter(r["original_split"] for r in rows if r["split"] == "test"))
```

Expected counts in species-ID order are 600, 700, 524, 674 and 296. Of 677 chromosome-test windows, 473 originally belonged to training, 69 to validation and 135 to testing. All 677 were excluded from fitting and validation in the chromosome refit. That split tests transfer to held-out chromosomes within the original benchmark, which had been used earlier in development.

### Prepare a new dataset from source annotations

1. Check the [preparation script](../src/prepare_dataset.py) against the downloaded ZIP. The historical reader expects `DeOri/BED/GR....bed.gz`, `DeOri/FASTA/GR....fasta.gz` and reference FASTAs in `DeOri/GEMONE/` (historical spelling). If a newer archive uses different directories, arrange a local working copy accordingly. The optional `--basic_info` argument expects an Excel workbook with a `basic_info` sheet. Omit it for the built-in five-species mapping. Use a fresh work directory, since the reader reuses existing extracts.
2. Use the fixed lengths 1,000, 1,000, 200, 800 and 400 bp in collection-ID order. For each required length, run the first stage with `--deori_zip`, `--work_dir`, `--out_dir`, a distinct `--scheme_name`, `--scheme fixed`, `--target_len` and `--seed 2026`. Use the relevant species folder under `<out_dir>/<scheme_name>/all/by_species/` for the second stage.
3. Run [the second stage](../src/stage2_build_neg_strategy_dataset.py) with `--source_data_dir` pointing to that folder, `--species` set to the DeOri identifier, `--length` to the input length, `--genome_map` to the local JSON, and `--neg_strategy near_only --seed 2026 --use_cd_hit --cd_hit_identity 0.80`. Use `--out_dir <DATA_ROOT>/near_only/<ID>/L<length>/seed2026`. The script requires CD-HIT-EST for clustering. The GC tolerances are 0.08 and 0.15, in fractions.
4. Check `train.csv`, `dev.csv` and `test.csv` against the original manifest in the recorded order, including sequence checksums. Expected totals are 1,953, 278 and 563. A fresh sampling run can differ from the archived rows. Use the manifest to identify the exact windows for paired analyses. See the [external data instructions](data_availability.md#external-cohorts) for the separate external preparation and screening.

The legacy file [selected_best_windows_by_val_auc.csv](../results/figure_source_tables/window_scan/selected_best_windows_by_val_auc.csv) reports scores at the input lengths used. Its filename does not establish a common selection rule. Only the *K. lactis* length matched the maximum validation ROC-AUC in the original scan.

## 4. Training

With the reconstructed data in place:

```bash
MODEL_NAME_OR_PATH=zhihan1996/DNABERT-2-117M \
DATA_ROOT=data/internal_benchmark_near_only \
GPU=0 \
bash scripts/run_final_rc_gatedfusion_checkpoint.sh
```

GPU memory requirements depend on driver, CUDA/PyTorch build, sequence lengths, and whether gradient checkpointing is enabled. The launcher's defaults reproduce the recorded seed-42 architecture but do not guarantee bitwise-identical floating-point results across GPU platforms.

## 5. Interpreting results

- Figure 1c gives equal weight to each species for pooling. The original joint comparisons in Figure 1d,e use pooled predictions from seed 42.
- Figure 1f summarizes five runs on the original splits. See the [repeated comparisons](../experiments/method_comparison/README.md) and [matched ablations](../experiments/reviewer2/README.md) for the underlying results.
- Figure 1g reports all five external cohorts after overlap removal. The two yORIpred subsets underwent additional screening and have different denominators.
- The original training threshold figures retain their legacy script names. The current supplementary threshold results are in Figure S4 and Table S6.
