"""Meeting-dataset tests. Run:  python -m unittest discover -s tests -v"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.dataset import ACTIONS, DatasetSim  # noqa: E402
from ghat.pullouts import choose_pullouts  # noqa: E402
from ghat.sim import SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from tests.test_sim import make_segments, write_road  # noqa: E402


def run(seed=3):
    df = make_segments(300, blind_from=600, blind_to=700)
    df["gradient_pct"] = 6.0
    road = load_road(write_road(df), verbose=False)
    po = choose_pullouts(road, min_len_m=25, min_spacing_m=250)
    p = SimParams(mode="v2v_rsu", seed=seed, duration_s=1500, arrival_rate_vph=40, rsu_s=(650.0,),
                  mix={"car": 0.5, "bus": 0.3, "truck": 0.2})
    sim = DatasetSim(road, po, p, horizon_s=600)
    for _ in range(int(p.duration_s / p.dt)):
        sim.step()
    return sim.rows


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = run()

    def test_has_meetings(self):
        self.assertGreater(len(self.rows), 0)
        self.assertTrue(any(r["n_actions"] >= 2 for r in self.rows))

    def test_deterministic(self):
        again = run()
        self.assertEqual([r["label"] for r in self.rows], [r["label"] for r in again])
        for a, b in zip(self.rows, again):
            for n in ACTIONS:
                ca, cb = a[f"cost_{n}"], b[f"cost_{n}"]
                self.assertTrue((math.isnan(ca) and math.isnan(cb)) or ca == cb)

    def test_label_is_min_cost(self):
        for r in self.rows:
            costs = {n: r[f"cost_{n}"] for n in ACTIONS if r[f"feasible_{n}"]}
            self.assertEqual(len(costs), r["n_actions"])
            self.assertEqual(r["label_cost"], min(costs.values()))
            self.assertEqual(r["label_cost"], costs[r["label"]])
            self.assertTrue(all(np.isnan(r[f"cost_{n}"]) for n in ACTIONS if not r[f"feasible_{n}"]))

    def test_heavy_never_uses_short_pullout(self):
        for r in self.rows:
            for tag in "ab":
                ln = r[f"{tag}_po_ahead_len"]
                if r[f"{tag}_heavy"] and not math.isnan(ln):
                    self.assertGreaterEqual(ln, 20.0)


if __name__ == "__main__":
    unittest.main()
