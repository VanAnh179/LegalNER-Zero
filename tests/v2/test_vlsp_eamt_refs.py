import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_vlsp_eamt_refs", ROOT / "scripts/v2/build_vlsp_eamt_refs.py")
refs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refs)


def seg(i, a, b):
    return {"segment_id": f"D:SEG_{i}", "sample_id": "D", "domain": "X", "text": "x" * (b - a),
            "source_raw_span": [a, b]}


def bead(i, kind, a, b, score=0.9):
    return {"split": "public_test", "sample_id": "D", "bead": i, "kind": kind, "score": score, "vi_start": a,
            "vi_end": b, "en_text": f"EN{i}", "vi_entities": [], "pairs": []}


class CleanUnitTest(unittest.TestCase):
    def setUp(self):
        segments = [seg(1, 0, 10), seg(2, 11, 20), seg(3, 21, 30), seg(4, 40, 50), seg(5, 60, 70), seg(6, 90, 99)]
        beads = [bead(1, "1-1", 0, 10), bead(2, "1-2", 11, 20), bead(3, "2-1", 21, 30),  # 2-3: drift pair
                 bead(5, "2-1", 40, 50),            # lone 2-1: not clean
                 bead(7, "1-1", 60, 80),            # bead holds text the segment lacks: not clean
                 bead(9, "1-1", 90, 99, score=0.4)]  # low alignment score: not clean
        _, self.units, self.stats = refs.build(segments, beads, refs.DEFAULT_STATUSES)
        self.by_beads = {tuple(u["beads"]): u for u in self.units}

    def test_drift_pair_is_one_clean_unit(self):
        unit = self.by_beads[(2, 3)]
        self.assertEqual(unit["segment_ids"], ["D:SEG_2", "D:SEG_3"])
        self.assertEqual(unit["ref"], "EN2 EN3")
        self.assertTrue(unit["clean"])
        self.assertEqual(self.stats["drift_pairs_joined"], 1)

    def test_clean_rules(self):
        self.assertTrue(self.by_beads[(1,)]["clean"])
        self.assertFalse(self.by_beads[(5,)]["clean"])
        self.assertFalse(self.by_beads[(7,)]["clean"])
        self.assertAlmostEqual(self.by_beads[(7,)]["bead_cover"], 0.5)
        self.assertFalse(self.by_beads[(9,)]["clean"])
        self.assertEqual(self.stats["clean_units"], 2)


if __name__ == "__main__":
    unittest.main()
