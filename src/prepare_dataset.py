from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from utils_fasta import (
    center_window,
    chromosome_aliases,
    clean_dna,
    gc_fraction,
    merge_intervals,
    n_fraction,
    overlaps_any,
    parse_bed,
    read_fasta_with_headers,
    write_fasta,
)

KNOWN_GENOME_SUBSTRINGS = {
    "GR00070001": "GCF_000027005.1",  # Pichia pastoris / Komagataella phaffii GS115
    "GR00070002": "sacCer1",          # Saccharomyces cerevisiae
    "GR00070003": "GCF_000002545.3",  # Candida glabrata
    "GR00070004": "GCF_000002945.1",  # Schizosaccharomyces pombe
    "GR00070005": "GCF_000002515.2",  # Kluyveromyces lactis
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def unzip_if_needed(deori_zip: Path, work_dir: Path) -> Path:
    root = work_dir / "DeOri"
    if root.exists():
        return root
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(deori_zip, "r") as zf:
        zf.extractall(work_dir)
    if not root.exists():
        # Some archives may unpack directly into work_dir.
        candidates = [p for p in work_dir.iterdir() if p.is_dir()]
        if len(candidates) == 1:
            return candidates[0]
        raise FileNotFoundError(f"Could not locate DeOri root under {work_dir}")
    return root


def read_basic_info(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        data = []
        names = {
            "GR00070001": "Pichia pastoris",
            "GR00070002": "Saccharomyces cerevisiae",
            "GR00070003": "Candida glabrata",
            "GR00070004": "Schizosaccharomyces pombe",
            "GR00070005": "Kluyveromyces lactis",
        }
        for k, v in names.items():
            data.append({"deori_id": k, "organism": v, "genome_build": KNOWN_GENOME_SUBSTRINGS[k]})
        return pd.DataFrame(data)
    df = pd.read_excel(path, sheet_name="basic_info")
    df = df[df["deori_id"].astype(str).str.startswith("GR")].copy()
    return df


def find_file(root: Path, deori_id: str, kind: str, genome_build: str | None = None) -> Path:
    if kind == "bed":
        matches = list((root / "BED").glob(f"{deori_id}.bed/{deori_id}.bed"))
        if not matches:
            matches = list((root / "BED").glob(f"{deori_id}.bed.gz"))
    elif kind == "ori_fasta":
        matches = list((root / "FASTA").glob(f"{deori_id}.fasta/{deori_id}.fasta"))
        if not matches:
            matches = list((root / "FASTA").glob(f"{deori_id}.fasta.gz"))
    elif kind == "genome":
        gdir = root / "GEMONE"  # DeOri archive uses this spelling.
        patterns = []
        if genome_build and isinstance(genome_build, str):
            if genome_build.lower().startswith("sgd/") or "saccer" in genome_build.lower():
                patterns.append("sacCer1")
            if genome_build.startswith("GCF_"):
                patterns.append(genome_build)
        patterns.append(KNOWN_GENOME_SUBSTRINGS.get(deori_id, ""))
        matches = []
        for pattern in patterns:
            if not pattern:
                continue
            matches.extend([p for p in gdir.iterdir() if p.is_file() and pattern in p.name])
            if matches:
                break
    else:
        raise ValueError(kind)
    if not matches:
        raise FileNotFoundError(f"No {kind} file found for {deori_id}")
    return sorted(matches)[0]


def discover_records(root: Path, basic_info: pd.DataFrame) -> List[dict]:
    records = []
    for _, row in basic_info.iterrows():
        deori_id = str(row["deori_id"])
        if not deori_id.startswith("GR"):
            continue
        genome_build = str(row.get("genome_build", ""))
        rec = {
            "deori_id": deori_id,
            "organism": str(row.get("organism", deori_id)),
            "bed": find_file(root, deori_id, "bed"),
            "ori_fasta": find_file(root, deori_id, "ori_fasta"),
            "genome": find_file(root, deori_id, "genome", genome_build),
        }
        records.append(rec)
    return records


def target_lengths_from_bed(records: List[dict], scheme: str, target_len: int, quantile: float, round_to: int, min_len: int, max_len: int) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for rec in records:
        rows = parse_bed(rec["bed"])
        lengths = np.array([r["end"] - r["start"] for r in rows], dtype=float)
        if scheme == "fixed":
            L = target_len
        elif scheme == "adaptive":
            raw = float(np.quantile(lengths, quantile))
            L = int(round(raw / round_to) * round_to)
            L = max(min_len, min(max_len, L))
        else:
            raise ValueError(f"Unknown scheme: {scheme}")
        out[rec["deori_id"]] = int(L)
    return out


def extract_positives(rec: dict, target_len: int, max_n_fraction: float) -> Tuple[List[dict], Dict[str, List[Tuple[int, int]]], Dict[str, str], Dict[str, str], Dict[str, str]]:
    seqs, headers = read_fasta_with_headers(rec["genome"])
    aliases = chromosome_aliases(headers)
    rows = parse_bed(rec["bed"])
    positives = []
    ori_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    skipped = 0
    for i, row in enumerate(rows):
        chrom_raw = row["chrom"]
        chrom = aliases.get(chrom_raw)
        if chrom is None or chrom not in seqs:
            skipped += 1
            continue
        start, end = int(row["start"]), int(row["end"])
        ori_intervals[chrom].append((start, end))
        win = center_window(start, end, target_len, len(seqs[chrom]))
        if win is None:
            skipped += 1
            continue
        w_start, w_end = win
        seq = clean_dna(seqs[chrom][w_start:w_end])
        if len(seq) != target_len or n_fraction(seq) > max_n_fraction:
            skipped += 1
            continue
        positives.append(
            {
                "sample_id": f"{rec['deori_id']}_pos_{i+1}",
                "sequence": seq,
                "label": 1,
                "deori_id": rec["deori_id"],
                "organism": rec["organism"],
                "chrom": chrom_raw,
                "chrom_resolved": chrom,
                "ori_start": start,
                "ori_end": end,
                "window_start": w_start,
                "window_end": w_end,
                "target_len": target_len,
                "gc": gc_fraction(seq),
                "source": "positive_centered_on_ori",
            }
        )
    ori_intervals = {k: merge_intervals(v) for k, v in ori_intervals.items()}
    if skipped:
        print(f"[WARN] {rec['deori_id']} skipped {skipped} positive intervals due to alias/length/N issues.")
    return positives, ori_intervals, seqs, headers, aliases


def expand_exclusion_intervals(ori_intervals: Dict[str, List[Tuple[int, int]]], seqs: Dict[str, str], flank: int) -> Dict[str, List[Tuple[int, int]]]:
    out = {}
    for chrom, intervals in ori_intervals.items():
        chrom_len = len(seqs[chrom])
        expanded = [(max(0, s - flank), min(chrom_len, e + flank)) for s, e in intervals]
        out[chrom] = merge_intervals(expanded)
    return out


def sample_one_negative(
    rng: random.Random,
    seqs: Dict[str, str],
    allowed_chroms: List[str],
    chrom_weights: List[float],
    target_len: int,
    exclusions: Dict[str, List[Tuple[int, int]]],
    used: Dict[str, List[Tuple[int, int]]],
    target_gc: float,
    max_n_fraction: float,
    gc_tol: float,
    max_attempts: int = 5000,
) -> dict | None:
    for _ in range(max_attempts):
        chrom = rng.choices(allowed_chroms, weights=chrom_weights, k=1)[0]
        chrom_len = len(seqs[chrom])
        if chrom_len < target_len:
            continue
        start = rng.randint(0, chrom_len - target_len)
        end = start + target_len
        if overlaps_any(start, end, exclusions.get(chrom, [])):
            continue
        if overlaps_any(start, end, used.get(chrom, [])):
            continue
        seq = clean_dna(seqs[chrom][start:end])
        if len(seq) != target_len or n_fraction(seq) > max_n_fraction:
            continue
        gcf = gc_fraction(seq)
        if abs(gcf - target_gc) > gc_tol:
            continue
        used[chrom].append((start, end))
        used[chrom] = merge_intervals(used[chrom])
        return {"sequence": seq, "chrom_resolved": chrom, "window_start": start, "window_end": end, "gc": gcf}
    return None


def sample_negatives_for_species(
    rec: dict,
    positives: List[dict],
    ori_intervals: Dict[str, List[Tuple[int, int]]],
    seqs: Dict[str, str],
    target_len: int,
    neg_ratio_before_qc: float,
    max_n_fraction: float,
    gc_tol: float,
    gc_relax_tol: float,
    exclusion_flank: int,
    seed: int,
) -> List[dict]:
    rng = random.Random(seed)
    exclusions = expand_exclusion_intervals(ori_intervals, seqs, exclusion_flank)
    allowed_chroms = sorted(exclusions.keys())
    chrom_weights = [max(1, len(seqs[c]) - target_len + 1) for c in allowed_chroms]
    used: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    n_want = int(math.ceil(len(positives) * neg_ratio_before_qc))
    if n_want <= 0:
        return []
    pos_gcs = [p["gc"] for p in positives]
    negatives = []
    for i in tqdm(range(n_want), desc=f"negative {rec['deori_id']}"):
        target_gc = pos_gcs[i % len(pos_gcs)]
        item = sample_one_negative(
            rng, seqs, allowed_chroms, chrom_weights, target_len, exclusions, used,
            target_gc, max_n_fraction, gc_tol,
        )
        if item is None:
            item = sample_one_negative(
                rng, seqs, allowed_chroms, chrom_weights, target_len, exclusions, used,
                target_gc, max_n_fraction, gc_relax_tol,
            )
        if item is None:
            continue
        negatives.append(
            {
                "sample_id": f"{rec['deori_id']}_neg_{len(negatives)+1}",
                "sequence": item["sequence"],
                "label": 0,
                "deori_id": rec["deori_id"],
                "organism": rec["organism"],
                "chrom": item["chrom_resolved"],
                "chrom_resolved": item["chrom_resolved"],
                "ori_start": -1,
                "ori_end": -1,
                "window_start": item["window_start"],
                "window_end": item["window_end"],
                "target_len": target_len,
                "gc": item["gc"],
                "source": "negative_random_non_ori_gc_matched",
            }
        )
    if len(negatives) < len(positives):
        print(f"[WARN] {rec['deori_id']} sampled only {len(negatives)} negatives for {len(positives)} positives.")
    return negatives


def exact_dedupe(df: pd.DataFrame) -> pd.DataFrame:
    # Remove identical sequences. If identical sequences have conflicting labels, drop all conflicting entries.
    conflict = df.groupby("sequence")["label"].nunique()
    bad = set(conflict[conflict > 1].index)
    if bad:
        df = df[~df["sequence"].isin(bad)].copy()
    df = df.drop_duplicates(subset=["sequence", "label"], keep="first").copy()
    return df.reset_index(drop=True)


def run_cd_hit(df: pd.DataFrame, out_dir: Path, identity: float, threads: int) -> pd.DataFrame:
    exe = shutil.which("cd-hit-est")
    if exe is None:
        print("[WARN] cd-hit-est not found. Falling back to exact deduplication only. Install cd-hit for 80% identity redundancy removal.")
        df = df.copy()
        df["cluster_id"] = [f"exact_{i}" for i in range(len(df))]
        return df
    fasta = out_dir / "all_samples_for_cdhit.fasta"
    clustered = out_dir / f"cdhit_c{identity:.2f}.fasta"
    records = []
    for idx, row in df.iterrows():
        records.append((f"idx{idx}|label{row.label}|{row.sample_id}", row.sequence))
    write_fasta(records, fasta)
    n_word = 5 if identity >= 0.7 else 4
    cmd = [exe, "-i", str(fasta), "-o", str(clustered), "-c", str(identity), "-n", str(n_word), "-M", "0", "-T", str(threads), "-d", "0"]
    print("[INFO] running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    clstr = Path(str(clustered) + ".clstr")
    cluster_for_idx: Dict[int, str] = {}
    current = None
    with open(clstr) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">Cluster"):
                current = line.replace(">", "")
                continue
            if current is None:
                continue
            marker = line.split(">", 1)[1].split("...", 1)[0]
            idx = int(marker.split("|", 1)[0].replace("idx", ""))
            cluster_for_idx[idx] = current
    df = df.copy()
    df["cluster_id"] = [cluster_for_idx.get(i, f"singleton_{i}") for i in range(len(df))]

    keep_indices = []
    dropped_mixed = 0
    for cid, group in df.groupby("cluster_id"):
        if group["label"].nunique() > 1:
            dropped_mixed += len(group)
            continue
        keep_indices.append(group.index[0])
    if dropped_mixed:
        print(f"[WARN] dropped {dropped_mixed} samples from mixed label CD-HIT clusters.")
    return df.loc[keep_indices].reset_index(drop=True)


def balance_species(df: pd.DataFrame, neg_pos_ratio: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    chunks = []
    for deori_id, g in df.groupby("deori_id"):
        pos = g[g.label == 1]
        neg = g[g.label == 0]
        n_neg = min(len(neg), int(round(len(pos) * neg_pos_ratio)))
        if len(pos) == 0 or n_neg == 0:
            print(f"[WARN] {deori_id} has pos={len(pos)} neg={len(neg)} after QC; skipping.")
            continue
        neg_keep = neg.sample(n=n_neg, random_state=seed) if len(neg) > n_neg else neg
        chunks.append(pd.concat([pos, neg_keep], ignore_index=True))
    out = pd.concat(chunks, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def stratified_split(df: pd.DataFrame, train_size: float, val_size: float, test_size: float, seed: int) -> Dict[str, pd.DataFrame]:
    df = df.copy().reset_index(drop=True)
    strat = df["deori_id"].astype(str) + "_" + df["label"].astype(str)
    sss1 = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    train_idx, rest_idx = next(sss1.split(df, strat))
    train_df = df.iloc[train_idx].copy()
    rest_df = df.iloc[rest_idx].copy().reset_index(drop=True)
    rest_strat = rest_df["deori_id"].astype(str) + "_" + rest_df["label"].astype(str)
    rel_val = val_size / (val_size + test_size)
    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=rel_val, random_state=seed + 1)
    val_idx, test_idx = next(sss2.split(rest_df, rest_strat))
    return {
        "train": train_df.reset_index(drop=True),
        "dev": rest_df.iloc[val_idx].reset_index(drop=True),
        "test": rest_df.iloc[test_idx].reset_index(drop=True),
    }


def write_splits(df: pd.DataFrame, out_dir: Path, seed: int, train_size: float, val_size: float, test_size: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # species ids must be stable in all splits
    species = sorted(df["deori_id"].unique())
    species2id = {s: i for i, s in enumerate(species)}
    df = df.copy()
    df["species_id"] = df["deori_id"].map(species2id).astype(int)
    with open(out_dir / "species2id.json", "w") as f:
        json.dump(species2id, f, indent=2)

    splits = stratified_split(df, train_size, val_size, test_size, seed)
    cols = [
        "sequence", "label", "species_id", "deori_id", "organism", "sample_id", "chrom", "chrom_resolved",
        "ori_start", "ori_end", "window_start", "window_end", "target_len", "gc", "source", "cluster_id",
    ]
    for name, sdf in splits.items():
        sdf[cols].to_csv(out_dir / f"{name}.csv", index=False)
    df[cols].to_csv(out_dir / "all_qc.csv", index=False)

    # Also write per-species splits for single-species baselines.
    bysp_dir = out_dir / "by_species"
    bysp_dir.mkdir(exist_ok=True)
    for deori_id, g in df.groupby("deori_id"):
        if min(g["label"].value_counts().to_dict().values()) < 3:
            continue
        sp_splits = stratified_split(g.reset_index(drop=True), train_size, val_size, test_size, seed)
        sp_out = bysp_dir / deori_id
        sp_out.mkdir(exist_ok=True)
        with open(sp_out / "species2id.json", "w") as f:
            json.dump({deori_id: int(g["species_id"].iloc[0])}, f, indent=2)
        for name, sdf in sp_splits.items():
            sdf[cols].to_csv(sp_out / f"{name}.csv", index=False)

    summary = {
        "total_after_qc": int(len(df)),
        "counts_by_species_label": df.groupby(["deori_id", "label"]).size().unstack(fill_value=0).to_dict(),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "target_lengths": df.groupby("deori_id")["target_len"].first().to_dict(),
        "gc_by_species_label": df.groupby(["deori_id", "label"])["gc"].mean().unstack().round(4).to_dict(),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare fixed-length DeOri positive/negative datasets for DNABERT2 ORI prediction.")
    ap.add_argument("--deori_zip", type=Path, required=True)
    ap.add_argument("--basic_info", type=Path, default=None)
    ap.add_argument("--work_dir", type=Path, default=Path("./work"))
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--scheme_name", type=str, default="fixed300")
    ap.add_argument("--scheme", choices=["fixed", "adaptive"], default="fixed")
    ap.add_argument("--target_len", type=int, default=300)
    ap.add_argument("--quantile", type=float, default=0.50)
    ap.add_argument("--round_to", type=int, default=100)
    ap.add_argument("--min_len", type=int, default=300)
    ap.add_argument("--max_len", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--neg_ratio_before_qc", type=float, default=3.0)
    ap.add_argument("--final_neg_pos_ratio", type=float, default=1.0)
    ap.add_argument("--max_n_fraction", type=float, default=0.0)
    ap.add_argument("--gc_match_tolerance", type=float, default=0.08)
    ap.add_argument("--gc_match_relax_tolerance", type=float, default=0.15)
    ap.add_argument("--exclusion_flank_multiplier", type=float, default=1.0)
    ap.add_argument("--use_cd_hit", action="store_true")
    ap.add_argument("--cd_hit_identity", type=float, default=0.80)
    ap.add_argument("--cd_hit_threads", type=int, default=8)
    ap.add_argument("--split_train", type=float, default=0.70)
    ap.add_argument("--split_val", type=float, default=0.15)
    ap.add_argument("--split_test", type=float, default=0.15)
    args = ap.parse_args()

    set_seed(args.seed)
    root = unzip_if_needed(args.deori_zip, args.work_dir)
    basic = read_basic_info(args.basic_info)
    records = discover_records(root, basic)
    target_lengths = target_lengths_from_bed(records, args.scheme, args.target_len, args.quantile, args.round_to, args.min_len, args.max_len)
    print("[INFO] target lengths:", target_lengths)

    all_rows = []
    for rec in records:
        deori_id = rec["deori_id"]
        L = target_lengths[deori_id]
        positives, ori_intervals, seqs, headers, aliases = extract_positives(rec, L, args.max_n_fraction)
        exclusion_flank = int(round(L * args.exclusion_flank_multiplier))
        negatives = sample_negatives_for_species(
            rec=rec,
            positives=positives,
            ori_intervals=ori_intervals,
            seqs=seqs,
            target_len=L,
            neg_ratio_before_qc=args.neg_ratio_before_qc,
            max_n_fraction=args.max_n_fraction,
            gc_tol=args.gc_match_tolerance,
            gc_relax_tol=args.gc_match_relax_tolerance,
            exclusion_flank=exclusion_flank,
            seed=args.seed + int(deori_id[-2:]),
        )
        all_rows.extend(positives)
        all_rows.extend(negatives)

    df = pd.DataFrame(all_rows)
    df["sequence"] = df["sequence"].map(clean_dna)
    df = df[df["sequence"].str.fullmatch(r"[ACGTN]+")]  # sanity
    df = exact_dedupe(df)

    scheme_dir = args.out_dir / args.scheme_name
    scheme_dir.mkdir(parents=True, exist_ok=True)
    if args.use_cd_hit:
        df = run_cd_hit(df, scheme_dir, args.cd_hit_identity, args.cd_hit_threads)
    else:
        df = df.copy()
        df["cluster_id"] = [f"exact_{i}" for i in range(len(df))]
    df = balance_species(df, args.final_neg_pos_ratio, args.seed)
    write_splits(df, scheme_dir / "all", args.seed, args.split_train, args.split_val, args.split_test)


if __name__ == "__main__":
    main()
