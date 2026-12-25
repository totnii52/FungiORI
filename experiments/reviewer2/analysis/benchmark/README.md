# Chromosome-held-out method comparison (Figure S9c and Table S16)

## What the comparison measures

Each species-specific support vector machine (SVM) uses the same training, validation and held-out chromosomes as the archived FungiORI chromosome experiment (1,745 / 372 / 677 windows across species). The fixed FungiORI predictions are from one joint run across species, seed 42. The comparator fits are independent within species. We report within-species differences in ROC-AUC and average precision (AP). We do not pool uncalibrated decision margins from different SVMs.

The result is conditional on these data, this chromosome allocation and these fitted models. It does not measure performance on unseen species, a fresh external cohort, or repeated training seeds.

- **Composition SVM** uses all 340 normalized counts of overlapping words of lengths 1–4, with a separate RBF SVM per species.
- **Dao refit** is an independently implemented adaptation of [Dao et al., Briefings in Bioinformatics (2021)](https://doi.org/10.1093/bib/bbaa017), using the same input windows as FungiORI. We follow the published feature families and subset sizes (Table 2 and the exception for S. pombe in the Results). P. pastoris uses the 380 highest-ranked features from the union of word frequencies and position-specific nucleotide indicators. K. lactis uses the top 168 word frequencies. S. pombe uses all 340 frequencies, so its two full-window SVM rows are the same fit. Figure S9c plots both rows with a small vertical offset.
- **Dao 300-bp sensitivity** uses the central 300 bp of each SVM input, which matches the window length in the paper. All SVMs in this comparison are retrained on these shorter inputs. FungiORI scores stay fixed and have the original input lengths. This sensitivity test holds loci constant but changes the sequence context available to the SVM. It is omitted from S9c and included in S16a–b.

The iORI-Euk paper trained its new yeast models on P. pastoris, S. pombe and K. lactis. Its web-server section (p. 1948) explains that S. cerevisiae was made available by integrating the earlier iORI-PseKNC method. We include Scer.fa in the overlap audit only. The public release did not supply a C. glabrata reference set. For the other two yeasts we report only the five-species composition benchmark.

These are retrained adaptations. The published high-level choices were inherited from a study with potentially related loci. The author-distributed feature indices, scaling rules, coefficients and fitted models were never applied to the study windows. No vendor executables were run. The posted yeast model headers confirm RBF kernels and the scaling rule files have 380, 340 and 168 entries, respectively. Training-data overlap in S16c precludes interpreting the unfiltered comparison to a frozen vendor model as independent.

## Protocol

We check each species, partition, sequence digest, coordinate, label and source ID against the archived chromosome manifest. We also verify that no chromosome, matched source group or exact within-species sequence crosses partitions. All candidates use the same assigned windows.

For a selected subset we rank features within training data by the two-class F-score. The numerator sums the squared deviations of the two class means from the training mean. The denominator sums their within-class sample variances. Stable ties follow feature order. We use training-set min–max scaling to [0,1] and apply it unchanged to held-out samples. The implementation is scikit-learn's libsvm-backed C-SVC. C ranges over powers of two with exponents −5, −3, …, 15 and gamma over −15, −13, …, 3. Maximum within-species validation ROC-AUC selects the pair, breaking exact ties by smaller C, then smaller gamma. Unlike the original published training protocol, these refits use the FungiORI validation chromosomes and fixed subset sizes, without a fresh internal search over truncation dimensions. The fitted training SVM is evaluated once on its test chromosomes. The test score is the signed SVM decision margin.

Differences are FungiORI minus comparator. Each interval uses 2,000 paired bootstrap draws within species. The resampling units are connected components of windows sharing a matched source identifier or overlapping genomic intervals, using the original full windows for all comparisons. Each draw samples the same number of components with replacement and applies identical multiplicities to both models. Percentiles 2.5 and 97.5 give descriptive intervals for the difference. They do not capture variability across chromosomes or training runs and have no multiplicity adjustment.

## Files

- `results/S16a.csv` contains 11 within-species comparisons, including all sensitivity rows. Only the P. pastoris full-window intervals for ROC-AUC exclude zero. The composition SVM has the higher AP point estimate for C. glabrata. The shorter-window sensitivity favors the SVM in K. lactis on both point estimates, with both intervals crossing zero.
- `results/S16b.csv` specifies resolution, feature counts and validation choices. `validation_grid.csv` stores all 110 candidates for every row.
- `results/S16c.csv` reports the public training overlap screen. A shared contiguous 50-base stretch on either strand flagged 223 of 286 positives in the four public training files combined by species. This is a potential overlap flag. Lack of a hit does not establish locus independence. Exact central-300 matches are counted separately.
- `results/S16d.csv` restates the previously reported S11a external comparison to the official [yORIpred](https://doi.org/10.1093/bib/bbaa304) scores. It is a cross-reference, not an additional training comparison. The two S. cerevisiae cohorts overlap and must remain separate.
- `results/paired_predictions.csv` stores within-species row ordinals (1-based, in test manifest order), anonymous component labels, class labels and paired scores. `provenance.json` records input hashes and software versions. No raw benchmark sequences, reference genomes, third-party archives or third-party executable files are included.

## Reproduction

The original analysis used Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, SciPy 1.13.1 and matplotlib 3.9.2. The plot and confidence intervals can be regenerated from the released results alone. From this directory run

```
python verify_scores.py results
python plot_comparison.py results/S16a.csv panels/S9c
```

For a refit, supply the reconstructed chromosome-partitioned benchmark under DATA (the folder immediately containing GR00070001 through GR00070005 with each L<width>/seed2026/{train,dev,test}.csv). HOLDOUT must contain manifest.csv and test_windows_scored.csv from results/chromosome_holdout. YORI is the previously released experiments/method_comparison/results/external directory. Substitute the corresponding paths.

```
python matched_benchmark.py --data DATA --holdout HOLDOUT --out rerun
python public_checks.py --data DATA --train TRAIN_RAR --offline OFFLINE_RAR --unrar UNRAR --yori YORI --out rerun
python verify_scores.py rerun
```

For the last two table sections, obtain the official training archive (file named `traning set.rar`) and offline release (`iORIEuk_OffLine.rar`) from the [iORI-Euk download page](http://lin-group.cn/server/iORI-Euk/download.html). The audit validates the exact SHA-256 digests recorded in public_checks.py and reads only named text entries with a locally installed UnRAR. Public archives are unnecessary to fit or evaluate the adaptation.

The [ORI-Explorer source release](https://github.com/Z-Abbas/ORI-Explorer/tree/b582d34497f8f75774ff0461fe058779da0f4bfb) provides nine named training and independent data files per split, without corresponding yeast datasets. The [PLANNER source release](https://github.com/ABILiLab/PLANNER/tree/893250b7f7d8158b0b75c0f8b267e0d103c033e2) provides fine-tuning and ensemble code but did not establish a traceable matched yeast training set in the materials reviewed. We report no performance estimates for either tool. This is not a claim that a future retraining comparison is impossible.

## Numerical precision and separate external comparisons

In S16a the *P. pastoris* 300-bp Dao sensitivity fit returned nearly constant decision scores across 124 windows (range about 1.32 × 10⁻¹⁵). The archived full-precision ranks give ROC-AUC 0.552 and AP 0.555. Rounding scores to 12 decimal places ties all predictions and gives ROC-AUC 0.500. The rankings and paired differences for this row are sensitive to floating-point precision. The matched 1,000-bp adaptation and the composition SVM are separate fits. The verifier reads round-trip precision and checks the tie diagnostic.

[Table S16d](results/S16d.csv) contains the two study subsets. [Table S16e](results/S16e.csv) gives the published *S. cerevisiae* benchmark, including the negative paired difference favoring yORIpred. The cohorts share 25 windows and are reported separately. To regenerate these two CSVs alone from this directory without downloading the training archives:

```bash
python -c "from pathlib import Path; from argparse import Namespace; from public_checks import previous; previous(Namespace(yori=Path('../../../method_comparison/results/external'), out=Path('results')))"
```
