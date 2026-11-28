"""Cartoon view tests. Run:  python -m unittest tests.test_anim -v"""
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat import anim  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_diversion import NO_PO, SCHED  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402


class TestAnim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)

    def run_sim(self, record):
        s = Sim(self.road, NO_PO, SimParams(duration_s=900), schedule=list(SCHED))
        if record:
            anim.attach(s)
        return s, s.run()

    def test_recording_does_not_change_results(self):
        _, (v1, m1, s1) = self.run_sim(False)
        _, (v2, m2, s2) = self.run_sim(True)
        self.assertEqual(s1, s2)
        pd.testing.assert_frame_equal(v1, v2)
        pd.testing.assert_frame_equal(m1, m2)

    def test_payload_and_page(self):
        s, (veh, meet, summ) = self.run_sim(True)
        p = anim.payload(s, veh, meet)
        self.assertEqual(len(p["div"]), summ["diverted"])
        self.assertTrue(p["veh"] and p["ev"])
        for v in p["veh"]:
            self.assertEqual(len(v["p"]), len(v["s"]))
        diverted = {d["id"] for d in p["div"]}
        self.assertTrue(all(v["s"].endswith("x") for v in p["veh"] if v["id"] in diverted))
        page = anim.html(p)
        self.assertIn("<canvas", page)
        json.loads(page.split("const D=")[1].split(", H=")[0])      # data is valid JSON


if __name__ == "__main__":
    unittest.main()
