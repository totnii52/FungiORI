#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build one species-window dataset with one of three negative strategies:
  random_only: use existing random negatives from length-scan data
  near_only: generate near-origin negatives from positive coordinates
  dual: 50% random negatives + 50% near-origin negatives

Designed for current ori-new project where random-only species-window datasets
already exist under:
  outputs_length_scan_species_best_v1/single_species/<SPECIES>/L<LENGTH>/data
"""
import argparse, json, random, shutil, subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMN_ALIASES = {
    "sequence": ["sequence", "seq", "dna", "Sequence"],
    "label": ["label", "y", "class", "Label"],
    "species": ["species", "species_id", "species_name", "Species"],
    "chrom": ["chrom", "chr", "chromosome", "seqid", "contig", "scaffold", "Chrom"],
    "start": ["start", "window_start", "ori_start", "Start"],
    "end": ["end", "window_end", "ori_end", "End"],
    "gc": ["gc", "GC", "gc_content"],
}

def find_col(df: pd.DataFrame, key: str, required: bool=True) -> Optional[str]:
    for c in COLUMN_ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Cannot find required column for {key}. Existing columns: {df.columns.tolist()}")
    return None

def gc_content(seq: str) -> float:
    seq = str(seq).upper()
    acgt = [b for b in seq if b in "ACGT"]
    if not acgt:
        return 0.0
    return (acgt.count("G") + acgt.count("C")) / len(acgt)

def n_fraction(seq: str) -> float:
    seq = str(seq).upper()
    return seq.count("N") / len(seq) if seq else 1.0

def standardize_columns(df: pd.DataFrame, species: str) -> pd.DataFrame:
    df = df.copy()
    seq_col = find_col(df, "sequence")
    label_col = find_col(df, "label")
    rename = {seq_col: "sequence", label_col: "label"}
    for key in ["species", "chrom", "start", "end", "gc"]:
        c = find_col(df, key, required=False)
        if c is not None:
            rename[c] = key
    df = df.rename(columns=rename)

    # For near-origin negative sampling, prefer the resolved chromosome/contig
    # name if available. In length-scan data, "chrom" can be a DeOri alias,
    # while "chrom_resolved" is often the actual FASTA key.
    if "chrom_resolved" in df.columns:
        if "chrom" in df.columns:
            df["chrom"] = df["chrom_resolved"].fillna(df["chrom"]).astype(str)
        else:
            df["chrom"] = df["chrom_resolved"].astype(str)
    if "species" not in df.columns:
        df["species"] = species
    else:
        df["species"] = df["species"].fillna(species).astype(str)
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df["label"] = df["label"].astype(int)
    if "gc" not in df.columns:
        df["gc"] = df["sequence"].map(gc_content)
    return df

def read_fasta(path: str) -> Dict[str, str]:
    genome, name, parts = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    genome[name] = "".join(parts).upper()
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
        if name is not None:
            genome[name] = "".join(parts).upper()
    if not genome:
        raise ValueError(f"No sequences found in FASTA: {path}")
    return genome

def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return not (a_end <= b_start or b_end <= a_start)

def build_exclusions(pos: pd.DataFrame, length: int, flank_mult: float) -> Dict[str, List[Tuple[int, int]]]:
    if "chrom" not in pos.columns or "start" not in pos.columns or "end" not in pos.columns:
        raise ValueError("Near-origin negatives require chrom/start/end columns in positive rows.")
    flank = int(round(length * flank_mult))
    ex = {}
    for _, r in pos.iterrows():
        chrom = str(r["chrom"])
        st = int(r["start"])
        en = int(r["end"])
        ex.setdefault(chrom, []).append((max(0, st - flank), en + flank))
    return ex

def interval_is_allowed(chrom: str, st: int, en: int, exclusions: Dict[str, List[Tuple[int, int]]]) -> bool:
    for a, b in exclusions.get(chrom, []):
        if overlap(st, en, a, b):
            return False
    return True

def sample_one_near_negative(r, genome, exclusions, rng, length, inner_mult, outer_mult,
                             max_n_fraction, gc_tolerance, max_attempts):
    chrom = str(r["chrom"])
    if chrom not in genome:
        # Try relaxed matching. DeOri aliases and FASTA headers are sometimes
        # not identical.
        chrom_norm = chrom.split()[0]
        matches = []
        for k in genome:
            k_norm = str(k).split()[0]
            if (
                k_norm == chrom_norm
                or k_norm.endswith(chrom_norm)
                or chrom_norm.endswith(k_norm)
            ):
                matches.append(k)
        if matches:
            chrom = matches[0]
        else:
            return None

    seq_ref = genome[chrom]
    chrom_len = len(seq_ref)
    st0 = int(r["start"])
    en0 = int(r["end"])
    target_gc = float(r.get("gc", gc_content(r["sequence"])))
    inner = int(round(length * inner_mult))
    outer = int(round(length * outer_mult))
    regions = [
        (max(0, st0 - outer), max(0, st0 - inner)),
        (min(chrom_len, en0 + inner), min(chrom_len, en0 + outer)),
    ]
    regions = [(a, b) for a, b in regions if b - a >= length]
    if not regions:
        return None
    for _ in range(max_attempts):
        a, b = rng.choice(regions)
        st = rng.randint(a, b - length)
        en = st + length
        if not interval_is_allowed(chrom, st, en, exclusions):
            continue
        seq = seq_ref[st:en].upper()
        if len(seq) != length:
            continue
        if any(x not in "ACGTN" for x in seq):
            continue
        if n_fraction(seq) > max_n_fraction:
            continue
        g = gc_content(seq)
        if abs(g - target_gc) > gc_tolerance:
            continue
        return {"sequence": seq, "chrom": chrom, "start": st, "end": en, "gc": g}
    return None

def run_cd_hit_and_filter(df: pd.DataFrame, out_dir: Path, identity: float, threads: int) -> pd.DataFrame:
    exe = shutil.which("cd-hit-est")
    if exe is None:
        print("[WARN] cd-hit-est not found; skip CD-HIT.")
        return df
    fasta = out_dir / "all_for_cdhit.fasta"
    out_fa = out_dir / f"cdhit_c{identity:.2f}.fasta"
    clstr = Path(str(out_fa) + ".clstr")
    with open(fasta, "w") as f:
        for i, row in df.iterrows():
            f.write(f">row{i}|label{int(row['label'])}\n{row['sequence']}\n")
    cmd = [exe, "-i", str(fasta), "-o", str(out_fa), "-c", str(identity), "-n", "5", "-M", "0", "-T", str(threads), "-d", "0"]
    print("[CD-HIT]", " ".join(cmd))
    subprocess.run(cmd, check=True)
    clusters, current = [], []
    with open(clstr) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">Cluster"):
                if current:
                    clusters.append(current)
                current = []
            else:
                if ">row" in line:
                    part = line.split(">row", 1)[1].split("|", 1)[0]
                    current.append(int(part))
        if current:
            clusters.append(current)
    keep, drop_mixed = set(), 0
    for cl in clusters:
        labels = set(int(df.loc[i, "label"]) for i in cl if i in df.index)
        if len(labels) > 1:
            drop_mixed += len(cl)
            continue
        keep.add(cl[0])
    print(f"[CD-HIT] keep representatives={len(keep)}, dropped mixed-label members={drop_mixed}")
    return df.loc[sorted(keep)].copy().reset_index(drop=True)

def balance_pos_neg(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    pos = df[df["label"] == 1].copy()
    neg = df[df["label"] == 0].copy()
    n = min(len(pos), len(neg))
    if n == 0:
        raise RuntimeError("No positive or negative samples after filtering.")
    pos = pos.sample(n=n, random_state=seed)
    neg = neg.sample(n=n, random_state=seed)
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

def split_7_1_2(df: pd.DataFrame, seed: int, train_ratio: float, val_ratio: float, test_ratio: float):
    y = df["label"].astype(int)
    train_df, tmp_df = train_test_split(df, train_size=train_ratio, random_state=seed, stratify=y)
    tmp_y = tmp_df["label"].astype(int)
    val_frac = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(tmp_df, train_size=val_frac, random_state=seed, stratify=tmp_y)
    return (train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True),
            val_df.sample(frac=1.0, random_state=seed).reset_index(drop=True),
            test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--neg_strategy", choices=["random_only", "near_only", "dual"], required=True)
    ap.add_argument("--genome_map", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--split_train", type=float, default=0.7)
    ap.add_argument("--split_val", type=float, default=0.1)
    ap.add_argument("--split_test", type=float, default=0.2)
    ap.add_argument("--near_inner_mult", type=float, default=1.0)
    ap.add_argument("--near_outer_mult", type=float, default=5.0)
    ap.add_argument("--exclusion_flank_mult", type=float, default=1.0)
    ap.add_argument("--gc_tolerance", type=float, default=0.08)
    ap.add_argument("--gc_relax_tolerance", type=float, default=0.15)
    ap.add_argument("--max_n_fraction", type=float, default=0.0)
    ap.add_argument("--max_attempts", type=int, default=1000)
    ap.add_argument("--use_cd_hit", action="store_true")
    ap.add_argument("--cd_hit_identity", type=float, default=0.8)
    ap.add_argument("--cd_hit_threads", type=int, default=8)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    source, out_dir = Path(args.source_data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    for split in ["train", "dev", "test"]:
        fp = source / f"{split}.csv"
        if not fp.exists():
            raise FileNotFoundError(fp)
        d = pd.read_csv(fp)
        d = standardize_columns(d, args.species)
        d["source_split"] = split
        parts.append(d)
    base = pd.concat(parts, ignore_index=True)
    base["sequence"] = base["sequence"].astype(str).str.upper()
    base = base[base["sequence"].map(lambda s: set(s).issubset(set("ACGTN")))].copy()
    base = base[base["sequence"].map(n_fraction) <= args.max_n_fraction].copy()

    pos = base[base["label"] == 1].copy()
    rand_pool = base[base["label"] == 0].copy()
    pos["neg_type"] = "positive"
    rand_pool["neg_type"] = "random"
    if len(pos) == 0:
        raise RuntimeError("No positives found.")
    output_parts = [pos]

    if args.neg_strategy == "random_only":
        if len(rand_pool) == 0:
            raise RuntimeError("No random negatives found.")
        neg = rand_pool.sample(n=min(len(rand_pool), len(pos)), random_state=args.seed).copy()
        neg["neg_type"] = "random"
        output_parts.append(neg)
    else:
        if args.genome_map is None:
            raise ValueError("--genome_map is required for near_only/dual")
        genome_map = json.load(open(args.genome_map))
        if args.species not in genome_map:
            raise KeyError(f"{args.species} not found in genome_map.")
        genome = read_fasta(genome_map[args.species])
        exclusions = build_exclusions(pos, args.length, args.exclusion_flank_mult)
        if args.neg_strategy == "near_only":
            n_near, n_random = len(pos), 0
        else:
            n_near = int(round(len(pos) * 0.5))
            n_random = len(pos) - n_near
        near_rows = []
        sample_pos = pos.sample(n=n_near, replace=(n_near > len(pos)), random_state=args.seed).copy()
        for _, r in sample_pos.iterrows():
            rec = sample_one_near_negative(r, genome, exclusions, rng, args.length, args.near_inner_mult,
                                           args.near_outer_mult, args.max_n_fraction, args.gc_tolerance,
                                           args.max_attempts)
            if rec is None and args.gc_relax_tolerance > args.gc_tolerance:
                rec = sample_one_near_negative(r, genome, exclusions, rng, args.length, args.near_inner_mult,
                                               args.near_outer_mult, args.max_n_fraction, args.gc_relax_tolerance,
                                               args.max_attempts)
            if rec is None:
                continue
            new_r = r.copy()
            for k, v in rec.items():
                new_r[k] = v
            new_r["label"] = 0
            new_r["neg_type"] = "near_origin"
            near_rows.append(new_r)
        print(f"[NEAR] requested={n_near}, generated={len(near_rows)} for species={args.species} L={args.length}")

        if near_rows:
            output_parts.append(pd.DataFrame(near_rows))

        if args.neg_strategy == "near_only" and len(near_rows) == 0:
            raise RuntimeError(
                "near_only generated 0 near-origin negatives. "
                "Most likely chrom names in positive CSV do not match genome FASTA headers, "
                "or near/GC/exclusion constraints are too strict. "
                "Check chrom/chrom_resolved columns and configs/genome_map.json."
            )
        if n_random > 0:
            rand = rand_pool.sample(n=min(n_random, len(rand_pool)), random_state=args.seed).copy()
            rand["neg_type"] = "random"
            output_parts.append(rand)

    full = pd.concat(output_parts, ignore_index=True)
    full = full.drop_duplicates(subset=["sequence", "label"]).copy().reset_index(drop=True)
    if args.use_cd_hit:
        full = run_cd_hit_and_filter(full, out_dir, args.cd_hit_identity, args.cd_hit_threads)
    full = balance_pos_neg(full, args.seed)
    train_df, val_df, test_df = split_7_1_2(full, args.seed, args.split_train, args.split_val, args.split_test)
    for name, d in [("train", train_df), ("dev", val_df), ("test", test_df)]:
        d.to_csv(out_dir / f"{name}.csv", index=False)

    summary = {
        "species": args.species, "length": args.length, "neg_strategy": args.neg_strategy,
        "source_data_dir": str(source), "out_dir": str(out_dir), "seed": args.seed,
        "split_ratio": {"train": args.split_train, "dev": args.split_val, "test": args.split_test},
        "n_total": int(len(full)), "n_pos": int((full["label"] == 1).sum()), "n_neg": int((full["label"] == 0).sum()),
        "neg_type_counts": full[full["label"] == 0]["neg_type"].value_counts().to_dict(),
        "split_sizes": {"train": len(train_df), "dev": len(val_df), "test": len(test_df)},
        "columns": full.columns.tolist(),
    }
    json.dump(summary, open(out_dir / "data_summary.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
