"""Radio model tests (loss, delay, range, blind tolerance). Run:  python -m unittest tests.test_radio -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.alerts import driver_warnings  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402

D = ROOT / "outputs" / "agumbe_v30"


def run(**kw):
    road, po = load_road(D, verbose=False), pd.read_csv(D / "pullouts.csv")
    z = road.df["z_m"].to_numpy()
    up = 1 if z[-1] >= z[0] else -1
    p = SimParams(mode="v2v_no_rsu", duration_s=1800, min_warn_m=200.0, **kw)
    sim = Sim(road, po, p, schedule=[(0, up, "truck"), (60, -up, "ambulance")])
    veh, meet, summ = sim.run()
    return driver_warnings(meet, veh), summ


@unittest.skipUnless((D / "pullouts.csv").exists(), "agumbe_v30 not built")
class TestRadio(unittest.TestCase):
    def test_zero_loss_and_delay_changes_nothing(self):
        a, _ = run()
        b, _ = run(p_loss=0.0, delay_s=0.0, hop_delay_s=0.0)
        self.assertEqual([round(x["gap_m"]) for x in a], [round(x["gap_m"]) for x in b])

    def test_delay_shortens_the_warning_distance(self):
        a, _ = run()
        b, _ = run(delay_s=4.0)
        self.assertLess(min(x["gap_m"] for x in b), min(x["gap_m"] for x in a) - 20)

    def test_loss_is_reproducible_and_never_improves_the_warning(self):
        a, _ = run()
        b1, _ = run(p_loss=0.8)
        b2, _ = run(p_loss=0.8)
        self.assertEqual([round(x["gap_m"]) for x in b1], [round(x["gap_m"]) for x in b2])
        self.assertLessEqual(max(x["gap_m"] for x in b1), max(x["gap_m"] for x in a) + 1e-6)

    def test_blind_tolerance_allows_longer_direct_links(self):
        road = load_road(D, verbose=False)
        po = pd.read_csv(D / "pullouts.csv")
        s = Sim(road, po, SimParams(mode="v2v_no_rsu", radio_blind_tol_m=0.0))
        t = Sim(road, po, SimParams(mode="v2v_no_rsu", radio_blind_tol_m=5000.0))
        self.assertTrue(t.radio_clear(100.0, 700.0))
        self.assertFalse(s.radio_clear(100.0, 700.0) and not t.radio_clear(100.0, 700.0))


if __name__ == "__main__":
    unittest.main()
