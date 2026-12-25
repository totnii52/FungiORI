# Code curation notes

The release was built by tracing manuscript figures back to training outputs, source tables, scripts, timestamps, and configuration values. Development backups, duplicated plot scripts, motif explorations not supporting a stable manuscript claim, and obsolete threshold panels were excluded.

## Deliberately excluded

- The pre-checkpoint-patch backup of the gated-fusion trainer.
- Early code snapshots and duplicated packaging directories.
- `final_species_lengths_v2.json`, whose 700/1000/500/2200/400 bp values were not read by the final seed-42 run.
- Legacy Figure 4C-D panels derived from the non-gated RC-LightConv model.
- The historical all-in-one `length_scan_pipeline.py`, which depended on a generic `src/train.py` not present in the final project and was therefore not a valid standalone release entry point. The canonical single-species trainer and committed window-scan source table are retained.
- Exploratory attention/motif pipelines that did not yet support a stable cross-species motif conclusion.

## Corrected for release

- `plot_joint_species_head_clear.py` now requires its committed upstream table and raises an error if the table is missing. The embedded fallback copied from a chat transcript was removed.
- Canonical run scripts use repository-relative paths and configurable environment variables.
- Figure S4c–d thresholds (legacy filenames Figure4C and Figure4D) are calculated from the final gated-fusion RC-LightConv validation predictions.
- The final checkpoint filename, byte size, and SHA-256 are recorded without committing the 480 MB binary.

## Scope of replication

The original component comparisons are single-run estimates. The six matched configurations in Figure 1f were evaluated with seeds 42–46 on the original partitions. The chromosome refit used one allocation and one seed. External cohort definitions and source downloads are in [data availability](data_availability.md).

Figure S1c uses [all 44 window results](../results/figure_source_tables/window_scan). The [historical plotter](https://github.com/totnii52/FungiORI/blob/6504326/scripts/plot_model0_custom_window_auc_lines.py) sorted by validation ROC-AUC, validation MCC, test ROC-AUC and length before overriding all five positions. The current plotter reads the five recorded lengths directly. These records establish what was used, but do not establish the historical choice rule or exclude earlier inspection of test results.

The original paths `figures/S8` and `figures/supplementary/panels` predate renumbering. Use the [current figure map](figure_code_map.csv) for the revision.
