"""Road surface + weather speed, deadlock prevention (look-ahead, fair turns), routing, voice. No internet needed.
Run:  python -m unittest tests.test_conditions_prevent -v"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat import conditions as CD, prevent as PV, voice as VO  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_diversion import NO_PO, SCHED  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402

PO = pd.DataFrame({"id": [1, 2, 3], "s_start_m": [1500.0, 3000.0, 4500.0], "s_end_m": [1530.0, 3030.0, 4530.0],
                   "length_m": [30.0, 30.0, 30.0]})


class TestConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)

    def test_default_is_unchanged(self):
        s = Sim(self.road, NO_PO, SimParams())
        self.assertTrue(np.all(s.mu == 0.38) and np.all(np.isinf(s.cap)))
        a = Sim(self.road, NO_PO, SimParams(duration_s=900), schedule=list(SCHED)).run()[2]
        b = Sim(self.road, NO_PO, SimParams(duration_s=900, surface=(), safe_speed=False), schedule=list(SCHED)).run()[2]
        self.assertEqual({k: v for k, v in a.items() if k != "mean_wait_s"}, {k: v for k, v in b.items() if k != "mean_wait_s"})

    def test_parse_and_grip(self):
        st = CD.parse_stretches("gravel 2000-2600, mud 4300-4100")
        self.assertEqual(st, ((2000.0, 2600.0, "gravel"), (4100.0, 4300.0, "mud")))
        with self.assertRaises(ValueError):
            CD.parse_stretches("lava 1-2")
        s = Sim(self.road, NO_PO, SimParams(surface=st, friction=0.30))
        i = self.road.idx(2100.0)
        self.assertAlmostEqual(s.mu[i], 0.30 * 0.30 / 0.38)                  # gravel in rain: lower than either
        self.assertLessEqual(s.prof[("car", 1)][i], 20 / 3.6 + 1e-9)          # gravel speed cap

    def test_speed_chain_checked(self):
        s = Sim(self.road, NO_PO, SimParams(friction=0.25, vis_cap_m=25.0))
        steps, f = CD.speed_chain(s, 1000.0, 1200.0, 1)
        ok, probs = CD.check_speed_chain(steps, f, s)
        self.assertTrue(ok, probs)
        self.assertTrue(f["advise"] < 30 and "too fast" in " ".join(steps))   # fog + heavy rain
        bad = steps[:-1] + ["Safe speed here: 29 km/h."]
        self.assertFalse(CD.check_speed_chain(bad, f, s)[0])
        safe = Sim(self.road, NO_PO, SimParams(friction=0.25, vis_cap_m=25.0, safe_speed=True))
        self.assertTrue(np.all(safe.prof[("car", 1)] <= s.prof[("car", 1)] + 1e-9))

    def test_parse_surface(self):
        n = 100
        df = pd.DataFrame({"s_m": np.arange(n) * 5.0, "lat": 13.0 + np.arange(n) * 4.5e-5, "lon": np.full(n, 75.0)})
        g = [dict(lat=a, lon=75.0) for a in df.lat[40:70]]
        out = CD.parse_surface({"elements": [{"tags": {"highway": "primary", "surface": "gravel"}, "geometry": g}]}, df)
        self.assertEqual(list(out.surface), ["gravel"])
        self.assertTrue(150 <= out.s_start_m[0] <= 200 and 345 <= out.s_end_m[0] <= 400)


class TestPrevent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)

    def run_sim(self, **kw):
        s = Sim(self.road, PO, SimParams(duration_s=1800, mode="v2v_rsu", rsu_s=(1000.0, 3000.0, 5000.0), **kw),
                schedule=list(SCHED))
        return s, s.run()[2]

    def test_turns_stop_deadlocks_and_chains_check(self):
        _, off = self.run_sim()
        s, on = self.run_sim(entry_turns=True, lookahead=True)
        self.assertGreater(off["deadlocks"], 0)
        self.assertEqual(on["deadlocks"], 0)
        self.assertEqual(on["collisions"], 0)
        self.assertTrue(s.lookahead_log)
        for e in s.lookahead_log:
            st = PV.hold_chain(s, e)
            ok, probs = PV.check_hold_chain(st, s, e)
            self.assertTrue(ok, (probs, st))
        e = s.lookahead_log[0]
        self.assertFalse(PV.check_hold_chain(PV.hold_chain(s, e) + ["It was 999 m away."], s, e)[0])

    def test_route_choice(self):
        s, S = self.run_sim(entry_turns=True, route_aware=True, alt_route_s=600.0)
        self.assertTrue(s.route_log and S["diverted"] >= len(s.route_log))
        for r in s.route_log:
            ok, probs = PV.check_route_chain(PV.route_chain(s, r), r)
            self.assertTrue(ok, probs)
        r = dict(s.route_log[0], other_s=s.route_log[0]["ghat_s"] + 5)          # other route not faster -> caught
        self.assertFalse(PV.check_route_chain(PV.route_chain(s, r), r)[0])
        rows, st = PV.compare_routes(900.0, 300.0, [dict(name="Via B", length_km=10, speed_kmh=40)])
        self.assertEqual(rows[0]["route"], "Via B")                            # 15 min < 20 min


class TestVoice(unittest.TestCase):
    def test_lines_checked(self):
        w = dict(t=10.0, gap_m=212.4, message="Warning to car #1 and bus #2: the vehicles are 212 m apart.",
                 action="car #1 (uphill) should get into the pull-out; the other vehicle slows down.")
        lines = VO.lines_from([w])
        self.assertEqual(len(lines), 1)
        t, s, src, ok = lines[0]
        self.assertTrue(ok and "212 metres" in s)
        self.assertFalse(VO.check_line("Vehicle coming, 300 metres ahead.", src)[0])   # invented number
        self.assertIn("speechSynthesis", VO.html(lines))


if __name__ == "__main__":
    unittest.main()
