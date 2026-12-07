"""Prepare S12 and S13 sections from the archived CSVs for the cumulative supplement."""
import argparse
import json
from pathlib import Path
import pandas as pd

def prepare(results):
    def read(name):
        return pd.read_csv(results / (name + ".csv"))
    labels = read("label_sources")
    species = dict(zip(labels.species,["P. pastoris","S. cerevisiae","C. glabrata","S. pombe","K. lactis"]))
    def section(title,note,df):
        df=df.copy()
        for col in ("species","model_species"):
            if col in df: df[col]=df[col].replace(species)
        return dict(title=title,note=note,columns=[c.replace("_"," ") for c in df.columns],rows=json.loads(df.to_json(orient="values",double_precision=15)))
    neg=read("negative_audit")
    overlap=neg[neg.source_bed_overlaps.gt(0)]
    s12=[
        section("S12a. Internal positive labels and source assays",
                "Counts refer to the DeOri source collection and retained windows. Assays are documented at collection level.",
                labels[["species","genome","assay_collection","pubmed","raw_n","positive_n","exact_bed_matches"]]),
        section("S12b. External evidence and retained samples",
                "Label 1 denotes an annotated ORI. ACS-centered identifies a positioning rule. Empty fields were not recorded.",
                read("external_evidence").drop(columns="source")),
        section("S12c. Duplicate coordinates and negative-window matching",
                "GC differences are absolute fractions among recoverable pairs. A control overlaps when its interval intersects a source BED interval.",
                labels[["species","raw_exact_duplicate_rows","sequence_label_duplicate_rows","negative_n","matched_pairs","median_abs_gc_gap","max_abs_gc_gap","gc_gap_over_008","raw_overlap_neg_n"]]),
        section("S12d. Controls intersecting source intervals",
                "Coordinates are zero-based half-open. Split is the chromosome-held-out allocation. Source IDs identify the intersected annotation records.",
                overlap[["species","sample_id","split","chrom","start","end","source_ids","max_overlap_bp","overlaps_parent"]])]
    defs=pd.DataFrame([
        ["P. pastoris","GC-ACS core density and local AT enrichment","Both-strand core hits per kb and peak AT fraction over 50 bp."],
        ["S. cerevisiae","Canonical 11-bp ACS","Best match count and density of near matches (at least 10 of 11 positions) on both strands."],
        ["C. glabrata","Related ACS-core proxy and local AT enrichment","Core measures as in S. cerevisiae and peak AT over 17 bp. Proxy for part of the published motif."],
        ["S. pombe","Local AT enrichment and homopolymer tracts","Peak AT over 50 bp and fraction of bases in runs of at least five consecutive A or T bases of the same kind."],
        ["K. lactis","Species-specific 50-bp ACS","Best two-strand score from a matrix estimated using fully contained anchors in training positives (87 for the original chromosome split)."]],columns=["species","feature set","definition"])
    models=read("feature_models")
    s13=[
        section("S13a. Biological feature definitions","Features were evaluated within species. GC denotes whole-window GC fraction.",defs),
        section("S13b. Chromosome-held-out ROC-AUC and average precision",
                "joint_minus_gc gives the paired AUC difference. Intervals use 2,000 source-locus bootstrap draws within fixed test chromosomes.",
                models.query("cohort=='chromosome_test'").drop(columns="cohort")),
        section("S13c. External evaluation of chromosome-trained feature models",
                "External estimates are descriptive. AP is average precision. No confidence interval was estimated for this analysis.",
                models.query("cohort=='external_descriptive'").drop(columns=["cohort","ci_low","ci_high"])),
        section("S13d. Refit after excluding ambiguous controls and their source partners",
                "The exclusion was applied in training, validation and testing. Intervals describe uncertainty on the retained test loci.",
                read("feature_models_overlap_sensitivity").drop(columns="cohort")),
        section("S13e. Species-specific versus shared residual classifier",
                "Original test partitions, seed 42. AUC differences are species-specific minus shared. Positive Brier gains denote smaller probability error with species-specific heads.",
                read("head_effects")[["species","n","shared_auc","aware_auc","delta_auc","delta_auc_low","delta_auc_high","brier_gain","brier_low","brier_high"]]),
        section("S13f. Probability-error reduction by feature strength and class",
                "High support denotes a score at or above the species validation median. Positive Brier gains favor species-specific heads. A one-window cell has no interval.",
                read("head_by_feature_and_label")),
        section("S13g. Difference in improvement between feature strata",
                "High minus low Brier gain with equal weights for positives and controls. A species with a one-window cell has no interval estimate.",
                read("head_effects")[["species","high_minus_low_gain","interaction_low","interaction_high"]]),
        section("S13h. Individual feature discrimination",
                "Higher scores designate positives for the univariate AUC. Within-pair concordance gives ties half credit. External rows are descriptive.",
                read("feature_by_species")),
        section("S13i. Retained pairs with absolute GC difference at most 0.02",
                "Overlap-screened pairs. Concordance counts ties as one half. Limits are conservative exact bounds.",
                read("tight_gc_pairs")),
        section("S13j. Frozen chromosome-held-out FungiORI scores after overlap exclusion",
                "The full model was evaluated on retained test windows with its original predictions fixed.",
                read("frozen_chromosome_model_overlap_sensitivity")),
        section("S13k. Original classifier comparison after overlap exclusion",
                "Shared and species-specific head predictions were kept fixed. Controls intersecting source records and their partners were excluded.",
                read("head_overlap_sensitivity")[["species","n","shared_auc","aware_auc","delta_auc","delta_auc_low","delta_auc_high"]])]
    return {"S12":s12,"S13":s13}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(prepare(a.results),ensure_ascii=False),encoding="utf-8")
