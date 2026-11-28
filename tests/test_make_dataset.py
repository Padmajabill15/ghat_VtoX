"""make_dataset --road on a tiny synthetic road. Run:  python -m unittest tests.test_make_dataset -v"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.test_sim import make_segments  # noqa: E402


class TestMakeDataset(unittest.TestCase):
    def test_road_appends_and_resumes(self):
        d = Path(tempfile.mkdtemp()) / "tiny"
        d.mkdir()
        seg = make_segments(300, blind_from=600, blind_to=700)
        seg["gradient_pct"] = 6.0
        seg.to_csv(d / "segments.csv", index=False)
        out = d.parent / "tiny_meetings.csv"
        cmd = [sys.executable, str(ROOT / "scripts" / "make_dataset.py"), "--road", str(d), "--seeds", "2",
               "--workers", "2", "--duration", "900", "--rate", "40", "--horizon", "300", "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        df = pd.read_csv(out)
        self.assertGreater(len(df), 0)
        self.assertEqual(set(df.road), {"tiny"})
        self.assertTrue(set(df.seed) <= {1, 2})
        n = len(df)
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)      # resume: nothing new to add
        self.assertEqual(len(pd.read_csv(out)), n)


if __name__ == "__main__":
    unittest.main()
