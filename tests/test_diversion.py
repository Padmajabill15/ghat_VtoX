"""Jam-limit diversion tests. Run:  python -m unittest tests.test_diversion -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat.alerts import alerts  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402

NO_PO = pd.DataFrame(columns=["id", "s_start_m", "s_end_m", "length_m"])
# two trucks meet head-on mid-road (no pull-outs -> stand-off), later cars/buses arrive while it lasts
SCHED = ([(0, 1, "truck"), (0, -1, "truck")] + [(300 + 15 * i, 1, "car") for i in range(20)]
         + [(300 + 15 * i, -1, "bus") for i in range(20)])


class TestDiversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)   # 6 km road, stand-off ~3 km in

    def run_sim(self, limit):
        s = Sim(self.road, NO_PO, SimParams(duration_s=900, jam_limit_m=limit), schedule=SCHED)
        return s, s.run()

    def test_default_limit_is_2km(self):
        self.assertEqual(SimParams().jam_limit_m, 2000.0)

    def test_vehicles_beyond_2km_divert_before_entering(self):
        s, (veh, meet, summ) = self.run_sim(2000.0)
        self.assertGreater(summ["diverted"], 0)
        self.assertEqual(summ["diverted"], len(s.diversions))
        for r in s.diversions:
            self.assertGreater(r["jam_m"], 2000.0)
        div = veh[veh.state == "diverted"]
        self.assertEqual(len(div), summ["diverted"])
        self.assertTrue(div.t_enter.isna().all())          # never entered the ghat road
        al = [a for a in alerts(meet, veh, s.diversions) if a["kind"] == "diversion"]
        self.assertTrue(al and "TAKE THE DIVERSION" in al[0]["action"])

    def test_diverted_wait_includes_detour(self):
        s, (veh, _, summ) = self.run_sim(2000.0)
        div = veh[veh.state == "diverted"]
        self.assertTrue(((div.wait_s - (div.t_divert - div.t_arrive) - s.p.detour_s).abs() < 1e-9).all())
        self.assertFalse(pd.isna(summ["mean_wait_s"]))      # diverted vehicles count in the mean wait

    def test_standoff_starts_before_deadlock_warning(self):
        s = Sim(self.road, NO_PO, SimParams(duration_s=900), schedule=SCHED)
        first = None
        for _ in range(1800):
            s.step()
            if s._standoff and first is None:
                first = s.t
        warn = s.results()[1].t_deadlock_warn.min()
        self.assertIsNotNone(first)
        self.assertLess(first, warn)

    def test_limit_off(self):
        _, (_, _, summ) = self.run_sim(0.0)
        self.assertEqual(summ["diverted"], 0)


if __name__ == "__main__":
    unittest.main()
