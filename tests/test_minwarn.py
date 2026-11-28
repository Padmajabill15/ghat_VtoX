"""Minimum warning distance tests. Run:  python -m unittest tests.test_minwarn -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.alerts import driver_warnings  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402


def run(mode, min_warn):
    d = ROOT / "outputs" / "agumbe_v30"
    road, po = load_road(d, verbose=False), pd.read_csv(d / "pullouts.csv")
    z = road.df["z_m"].to_numpy()
    up = 1 if z[-1] >= z[0] else -1
    sim = Sim(road, po, SimParams(mode=mode, duration_s=1800, min_warn_m=min_warn),
              schedule=[(0, up, "truck"), (60, -up, "ambulance")])
    return sim.run()


@unittest.skipUnless((ROOT / "outputs" / "agumbe_v30" / "pullouts.csv").exists(), "agumbe_v30 not built")
class TestMinWarn(unittest.TestCase):
    def test_warning_comes_at_least_200m_away(self):
        veh, meet, summ = run("v2v_no_rsu", 200.0)
        w = driver_warnings(meet, veh)
        self.assertTrue(w)
        self.assertGreater(min(x["gap_m"] for x in w), 190.0)

    def test_off_keeps_old_behaviour(self):
        veh, meet, _ = run("v2v_no_rsu", 0.0)
        self.assertLess(min(x["gap_m"] for x in driver_warnings(meet, veh)), 100.0)

    def test_hidden_second_vehicle_is_also_warned_early(self):
        d = ROOT / "outputs" / "agumbe_v30"
        road, po = load_road(d, verbose=False), pd.read_csv(d / "pullouts.csv")
        z = road.df["z_m"].to_numpy()
        up = 1 if z[-1] >= z[0] else -1
        sched = [(0, up, "car"), (40, up, "truck"), (80, up, "bus"), (120, up, "car"),
                 (0, -up, "car"), (30, -up, "truck"), (70, -up, "bus"), (110, -up, "truck")]
        veh, meet, _ = Sim(road, po, SimParams(mode="v2v_no_rsu", duration_s=3600, min_warn_m=200.0),
                           schedule=sched).run()
        self.assertGreater(min(x["gap_m"] for x in driver_warnings(meet, veh)), 190.0)

    def test_no_radio_mode_ignores_it(self):
        veh, meet, _ = run("no_warning", 200.0)
        self.assertEqual(driver_warnings(meet, veh), [])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless((ROOT / "outputs" / "agumbe_v30" / "pullouts.csv").exists(), "agumbe_v30 not built")
class TestQueueRelay(unittest.TestCase):
    def _run(self, qgap):
        d = ROOT / "outputs" / "agumbe_v30"
        road, po = load_road(d, verbose=False), pd.read_csv(d / "pullouts.csv")
        z = road.df["z_m"].to_numpy()
        up = 1 if z[-1] >= z[0] else -1
        sim = Sim(road, po, SimParams(mode="v2v_no_rsu", duration_s=1800, min_warn_m=200.0, queue_gap_m=qgap),
                  schedule=[(0, up, "car"), (4, up, "car"), (8, up, "car"), (60, -up, "ambulance")])
        veh, meet, _ = sim.run()
        return sim, driver_warnings(meet, veh)

    def test_follower_warned_earlier_with_relay(self):
        _, off = self._run(0.0)
        sim, on = self._run(200.0)
        self.assertTrue(sim.relays)
        self.assertGreater(max(x["gap_m"] for x in on), max(x["gap_m"] for x in off) + 5)
