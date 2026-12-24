# Data sources and model availability

The [analysis snapshot](https://github.com/totnii52/FungiORI/tree/1791d6a3ae454e143802746c572469a547e00ce2) includes code, model configuration, split manifests, figure data and predictions. The instructions below identify the third-party inputs for the revised study. The [reproduction guide](reproducibility.md) describes how to verify the recorded windows and how to repeat the preparation steps.

## Internal benchmark

The five internal positive collections came from [DeOri 10.0](https://doi.org/10.1093/gpbjnl/qzae076). The final benchmark contains 1,397 annotated windows and 1,397 matched controls. OriDB contributed to two **external** cohorts only.

1. Open the [DeOri 10.0 download table](https://tubic.tju.edu.cn/deori10/download). Search for each identifier below and select the five yeast collections. Use the individual collections rather than the reference-origin packages for other organisms at the top of the page.
2. Choose **Download**, **Genome location file (BED)** and **Genome sequences (FASTA)**. Preserve the ZIP and accompanying basic information. Check the identifiers and original BED row counts against the table before deduplication. The [source audit](../experiments/origin_features/results/label_sources.csv) lists the assays and PubMed identifiers.
3. Use the versioned reference FASTAs below. Keep accession suffixes and chromosome names. Copy [the genome map template](../configs/genome_map.template.json) to a local file outside version control and enter absolute paths to the uncompressed FASTAs.

| DeOri collection | Species | BED rows | Reference and download | Input (bp) | Positives / controls |
|---|---|---:|---|---:|---:|
| [GR00070001](https://tubic.tju.edu.cn/deori10/browse/organism/GR00070001) | *Pichia pastoris* | 311 | [GCF_000027005.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000027005.1/) · [FASTA.gz](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/027/005/GCF_000027005.1_ASM2700v1/GCF_000027005.1_ASM2700v1_genomic.fna.gz) | 1000 | 300 / 300 |
| [GR00070002](https://tubic.tju.edu.cn/deori10/browse/organism/GR00070002) | *Saccharomyces cerevisiae* | 366 | [UCSC sacCer1](https://hgdownload.soe.ucsc.edu/goldenPath/sacCer1/bigZips/) · [chromFa.zip](https://hgdownload.soe.ucsc.edu/goldenPath/sacCer1/bigZips/chromFa.zip) | 1000 | 350 / 350 |
| [GR00070003](https://tubic.tju.edu.cn/deori10/browse/organism/GR00070003) | *Candida glabrata* | 275 | [GCF_000002545.3](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000002545.3/) · [FASTA.gz](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/545/GCF_000002545.3_ASM254v2/GCF_000002545.3_ASM254v2_genomic.fna.gz) | 200 | 262 / 262 |
| [GR00070004](https://tubic.tju.edu.cn/deori10/browse/organism/GR00070004) | *Schizosaccharomyces pombe* | 348 | [GCF_000002945.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000002945.1/) · [FASTA.gz](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/945/GCF_000002945.1_ASM294v2/GCF_000002945.1_ASM294v2_genomic.fna.gz) | 800 | 337 / 337 |
| [GR00070005](https://tubic.tju.edu.cn/deori10/browse/organism/GR00070005) | *Kluyveromyces lactis* | 148 | [GCF_000002515.2](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000002515.2/) · [FASTA.gz](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/002/515/GCF_000002515.2_ASM251v1/GCF_000002515.2_ASM251v1_genomic.fna.gz) | 400 | 148 / 148 |

For *S. cerevisiae*, use the **1 October 2003** S288C reference from UCSC. Unzip `chromFa.zip` and concatenate the chromosome FASTAs into `sacCer1.fa`, preserving the original headers (`chr1` through `chr16` and `chrM`). Assembly names refer to reference sequences and do not imply that every source assay used that strain.

The archived [reference audit](../experiments/reviewer2/analysis/audit/results/input_verification.csv) gives filenames, file hashes, token counts and exact-match counts. Whole-file hashes can vary with FASTA wrapping and chromosome order. The sequence checksums in the [window manifest](../results/chromosome_holdout/manifest.csv) are independent of that formatting. The downloads above reproduced all 2,794 recorded window checksums, including all 700 for `sacCer1`. This verifies sequence extraction, not assay confidence or independence between studies.

## External cohorts

These datasets cover the same five species as the training data. The source collections can share loci with DeOri. Counts below are **after** screening against the internal benchmark, before any additional yORIpred screening.

| Species | Third-party source and input | Retained positives / controls |
|---|---|---:|
| *P. pastoris* | [Liachko et al., Table S3 (XLSX)](https://doi.org/10.1371/journal.pgen.1004169.s011), compiled PpARS list. Supply the workbook with `--p-pastoris-xlsx`. | 6 / 253 |
| *S. cerevisiae* | [OriDB, all available origins](https://cerevisiae.oridb.org/download_data.php) and [chromosome FASTAs, 01-Oct-2003](https://cerevisiae.oridb.org/cerevisiae_fasta.tgz). | 122 / 313 |
| *C. glabrata* | [Descorps-Declère et al., Additional file 7](https://link.springer.com/article/10.1186/s12915-015-0177-6), ARS positions, coverage and fitness. The study parser uses a PDF rendering of this table via `--c-glabrata-pdf`. Preserve chromosome headings and the ARS, Start, End and Size columns. | 10 / 221 |
| *S. pombe* | [OriDB, all available origins](https://pombe.oridb.org/download_data.php) and [chromosome FASTAs, 01-Oct-2011](https://pombe.oridb.org/pombe_fasta.tgz). | 36 / 41 |
| *K. lactis* | [Liachko et al., Table S1 (CSV)](https://doi.org/10.1371/journal.pgen.1000946.s012). Supply the KlARS and ACS coordinates with `--k-lactis-csv`. | 3 / 126 |

- **OriDB**. From *Collated data*, choose *All available replication origins* and export the tab-delimited table. Keep all confidence classes so that candidate controls can be screened against all annotated sites. The positive set uses only `Confirmed` records. For each species, place the table (`Tab-delimited.txt` or `Comma-delimited.txt`) and extracted chromosome FASTA files into a single ZIP for [prepare_external_ori_binary.py](../scripts/prepare_external_ori_binary.py). Use `--cerevisiae-zip` and `--pombe-zip`. Do not put the compressed TAR itself inside the ZIP.
- **Other three species**. Use [prepare_external_three_species_v2.py](../scripts/prepare_external_three_species_v2.py) with the three source tables above and the corresponding NCBI FASTAs. Use `--p-pastoris-fasta`, `--c-glabrata-fasta` and `--k-lactis-fasta`. Check the parsed *C. glabrata* identifiers and coordinates against the source because PDF layout can change. The [evidence summary](../experiments/origin_features/results/external_evidence.csv) reports the retained label classes.
- **Filtering**. The [external audit](../scripts/audit_and_plot_external_five_species.py) screens against same-species internal windows for genomic overlap, exact sequence identity on either strand and canonical 15-mer containment of at least 0.80. Compare original and retained counts with the [five-species results](../results/external_validation/generalization_metrics_with_ci.csv). The external cohorts are not a test of transfer to unseen species.

## Encoder and comparator resources

- **DNABERT-2**. Obtain the [pretrained 117M model and tokenizer](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/main) from `zhihan1996/DNABERT-2-117M`. Set `MODEL_NAME_OR_PATH` to the model ID or local directory. Check the tokenizer file against `tokenizer_sha256` in the reference audit. The exact historical model revision was not recorded in that audit.
- **yORIpred**. The [provider's dataset page](http://thegleelab.org/yORIpred/yORIData.html) links the four training files for [PP](http://thegleelab.org/yORIpred/bmark-Dset/PP.txt), [SC](http://thegleelab.org/yORIpred/bmark-Dset/SC.txt), [SP](http://thegleelab.org/yORIpred/bmark-Dset/SP.txt) and [KL](http://thegleelab.org/yORIpred/bmark-Dset/KL.txt). Keep those filenames in `AUDIT_DIR` for the [overlap checks](../experiments/method_comparison/scripts/overlap/). An exact shared segment of at least 50 bp on either strand excluded all six external *P. pastoris* positives and all three *K. lactis* positives. The paper reports the two eligible study subsets after additional mapping checks, `paper_SC` (330 windows) and `paper_SP` (40). The separate published benchmark in the historical comparison archive is outside those two estimates.
- **iORI-Euk**. The [provider's downloads](http://lin-group.cn/server/iORI-Euk/download.html) include the [training archive](http://lin-group.cn/server/iORI-Euk/data/traning%20set.rar) (provider spelling `traning set.rar`) and [offline release](http://lin-group.cn/server/iORI-Euk/data/iORIEuk_OffLine.rar). These support the [public-file checks](../experiments/reviewer2/analysis/benchmark/public_checks.py). The [adaptation](../experiments/reviewer2/analysis/benchmark/README.md) was refitted on the study's chromosome partitions.

## Release boundaries

The repository includes validation and test predictions, split identifiers, coordinates, sequence hashes and analysis summaries. Full source archives, the complete processed sequence dataset and the trained FungiORI checkpoint are excluded. The SHA-256 of the original 479,723,092-byte checkpoint is `739b5c6b6373b0dcec3840b6e8101461eaf0e65a0189b0091b6102799228b5b6`.

The links above point to the providers. Record the retrieval date and file checksums when downloading. Original download dates and immutable database snapshots are not available for every source. Database revisions, table formats and preprocessing order may affect a fresh reconstruction. Verify the archived coordinates and hashes before using regenerated files for a matched comparison.
