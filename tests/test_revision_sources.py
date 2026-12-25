"""Regression checks for the window curves and external comparisons."""
import csv
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from scripts.plot_model0_custom_window_auc_lines import SCAN, inputs_used, load_summary

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "experiments/reviewer2/analysis/benchmark/results"
EXTERNAL = ROOT / "experiments/method_comparison/results/external"


class RevisionSources(unittest.TestCase):
    def test_window_grid_and_markers(self):
        runs = pd.read_csv(SCAN / "model0_window_scan_all_runs.csv")
        summary = load_summary(SCAN / "model0_window_scan_summary_by_window.csv")
        keys = ["species", "length"]
        paired = summary.merge(runs, on=keys, validate="one_to_one")
        self.assertEqual(len(runs), 44)
        self.assertEqual(len(paired), 44)
        self.assertTrue(paired.n.eq(1).all() and paired.seed.eq(2026).all())
        for split in ("train", "val", "test"):
            np.testing.assert_allclose(paired[split+"_auc_mean"], paired[split+"_auc"],
                                       atol=1e-12, rtol=0)
        used = inputs_used(summary)
        self.assertEqual(used.length.tolist(), [1000, 1000, 200, 800, 400])
        legacy = pd.read_csv(SCAN / "selected_best_windows_by_val_auc.csv")
        self.assertEqual(len(used.merge(legacy, on=keys, validate="one_to_one")), 5)
        maxima = summary.groupby("species").val_auc_mean.max()
        self.assertEqual(used[used.val_auc_mean == used.species.map(maxima)].species.tolist(),
                         ["GR00070005"])
        # The plotted markers should not move if any performance scores change.
        changed = summary.assign(val_auc_mean=0.1, test_auc_mean=0.9, val_mcc_mean=0)
        self.assertEqual(inputs_used(changed).length.tolist(), used.length.tolist())
        with self.assertRaises(ValueError):
            inputs_used(summary.iloc[1:])

    def test_cohort_separation(self):
        d = pd.read_csv(BENCH / "S16d.csv")
        e = pd.read_csv(BENCH / "S16e.csv")
        self.assertEqual((len(d), len(e)), (4, 2))
        self.assertEqual(set(d.source), {"S11a"})
        self.assertEqual(set(e.source), {"public_SC"})
        for frame, name, stem, n in [(d, "Study S. cerevisiae", "paper_SC", 330),
                                     (d, "Study S. pombe", "paper_SP", 40),
                                     (e, "Published S. cerevisiae", "public_SC", 176)]:
            source = pd.read_csv(EXTERNAL / (stem+"_comparison.csv"))
            result = frame[frame.cohort == name]
            self.assertEqual(set(result.metric), {"roc_auc", "average_precision"})
            for row in result.itertuples():
                match = source[source.metric == row.metric].set_index("model")
                diff = match.loc["FungiORI_minus_yORIpred"]
                self.assertEqual(row.positive + row.controls, n)
                self.assertEqual(row.loci, diff.loci)
                np.testing.assert_allclose(
                    [row.fungiori, row.yORIpred, row.difference, row.low, row.high],
                    [match.loc["FungiORI"].estimate, match.loc["yORIpred"].estimate,
                     diff.estimate, diff.ci_low, diff.ci_high], atol=1e-12, rtol=0)
        public, study = [pd.read_csv(EXTERNAL / (stem+"_paired_predictions.csv"))
                         for stem in ("public_SC", "paper_SC")]
        hits = public.reset_index().merge(study, on="chrom")
        hits = hits[(hits.start_x < hits.end_y) & (hits.start_y < hits.end_x)]
        self.assertEqual(hits["index"].nunique(), 25)

    def test_figure_map(self):
        with (ROOT / "docs/figure_code_map.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for key in ("training_or_data_code", "plot_code", "committed_source"):
                for path in row[key].split(";"):
                    if "/" in path:
                        self.assertTrue((ROOT / path).exists(), path)
