# Data and model availability

## Source data

Experimentally supported ORI coordinates were collected from DeOri 10.0 and, for *S. cerevisiae* and *S. pombe*, OriDB. These are third-party scientific resources. The Git repository therefore provides reconstruction code and provenance, but does not assert a right to redistribute the complete source databases or genome FASTA files.

The source workspace used the following mapping:

| DeOri ID | Species | Reference used in the analysis |
|---|---|---|
| GR00070001 | *Pichia pastoris* | GCF_000027005.1 |
| GR00070002 | *Saccharomyces cerevisiae* | UCSC `sacCer1` FASTA; confirm a contemporary assembly identifier before final publication |
| GR00070003 | *Candida glabrata* | GCF_000002545.3 |
| GR00070004 | *Schizosaccharomyces pombe* | GCF_000002945.1 |
| GR00070005 | *Kluyveromyces lactis* | GCF_000002515.2 |

`configs/genome_map.template.json` shows how local FASTA paths are supplied. The exact strain, assembly accession, taxonomic synonym, download date, and source URL should be included in the final archived dataset metadata.

## What is committed here

- Final validation and test probabilities for the manuscript's seed-42 checkpoint.
- Compact source tables underlying the main ablation and threshold figures.
- Summary tables and audit metadata for external validation.
- Corrected Figure 4C-D and supplementary vector figures.

The committed prediction tables are analysis outputs, not substitutes for the source sequence dataset.

## What is not committed

- The 78.95 MiB sequence-level internal benchmark.
- Genome FASTA files and complete DeOri/OriDB downloads.
- Third-party HTML snapshots collected during the *S. pombe* audit.
- The 479,723,092-byte final checkpoint.

The manuscript checkpoint SHA-256 is:

```text
739b5c6b6373b0dcec3840b6e8101461eaf0e65a0189b0091b6102799228b5b6
```

## Archival release recommended before publication

1. Deposit the complete minimum dataset, checkpoint, machine-readable metadata, and checksum manifest in Zenodo or an appropriate discipline repository.
2. Preserve the Git commit and create a versioned GitHub release.
3. Connect the GitHub release to the archival repository so a DOI is minted for the immutable version.
4. Add the DOI to `CITATION.cff`, this document, and the manuscript's Data/Code Availability statements.
5. Cite the archived dataset and software as formal references; do not cite a placeholder DOI.

Any restrictions imposed by DeOri, OriDB, genome providers, or other third parties must be stated explicitly in the manuscript and repository metadata.
