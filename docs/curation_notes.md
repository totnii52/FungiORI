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
- Corrected Figure 4C-D thresholds are calculated from the final gated-fusion RC-LightConv validation predictions.
- The final checkpoint filename, byte size, and SHA-256 are recorded without committing the 480 MB binary.

## Remaining scientific work

The final model and several ablations have only one recorded run. Multi-seed uncertainty should be added before strong stability claims are made. External-validation Methods and exact source-assembly metadata also need to be completed in the manuscript.
