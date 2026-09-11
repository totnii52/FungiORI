# Data directory

Sequence-level benchmark data are not committed to Git. Obtain the source annotations and reference genomes described in [`docs/data_availability.md`](../docs/data_availability.md), then use the data-construction scripts in `src/`.

For training, arrange the selected-window datasets as:

```text
data/internal_benchmark_near_only/
  GR00070001/L1000/{train,dev,test}.csv
  GR00070002/L1000/{train,dev,test}.csv
  GR00070003/L200/{train,dev,test}.csv
  GR00070004/L800/{train,dev,test}.csv
  GR00070005/L400/{train,dev,test}.csv
```

Each split must contain the fields expected by the training scripts, including `sequence` and `label`. Keep provenance and source-database identifiers with the data release even when they are not model inputs.
