import ast
import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LENGTHS = {
    "GR00070001": 1000,
    "GR00070002": 1000,
    "GR00070003": 200,
    "GR00070004": 800,
    "GR00070005": 400,
}


class ReleaseIntegrityTests(unittest.TestCase):
    def test_final_configuration(self):
        metrics = json.loads((ROOT / "results" / "final_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["cfg"], "joint_species_head_gatedfusion_rc_lightconv")
        self.assertEqual(metrics["seed"], 42)

    def test_training_lengths_match_release(self):
        tree = ast.parse((ROOT / "src" / "train_dnabert2_joint_species_aware.py").read_text(encoding="utf-8"))
        value = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LENGTHS" for t in node.targets):
                value = ast.literal_eval(node.value)
                break
        self.assertEqual(value, EXPECTED_LENGTHS)

    def test_corrected_thresholds(self):
        path = ROOT / "figures" / "figure4_final" / "Figure4C_final_GF_RC_LightConv_thresholds.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        actual = {row["species"]: float(row["species_threshold"]) for row in rows}
        expected = dict(zip(EXPECTED_LENGTHS, [0.72, 0.92, 0.80, 0.895, 0.05]))
        for species, threshold in expected.items():
            self.assertAlmostEqual(actual[species], threshold, places=6)

    def test_git_payload_has_no_oversized_file(self):
        oversized = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.stat().st_size > 50 * 1024 * 1024]
        self.assertEqual(oversized, [])


if __name__ == "__main__":
    unittest.main()
