"""Ambulance priority, including extreme cases (ambulance at the back of a long queue, convoys both ways, two
ambulances, no pull-out reachable). No internet needed.  Run:  python -m unittest tests.test_ambulance -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat import prevent as PV, voice as VO  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402

PO = pd.DataFrame({"id": list(range(1, 9)), "s_start_m": [700.0 * i for i in range(1, 9)],
                   "s_end_m": [700.0 * i + 30 for i in range(1, 9)], "length_m": [30.0] * 8})
RSU = tuple(500.0 * i for i in range(13))
QUEUE = [(i * 3.0, 1, ["truck", "bus"][i % 2]) for i in range(8)] + [(30.0, 1, "ambulance")]
BUSY = ([(i * 8.0, -1, ["truck", "bus"][i % 2]) for i in range(5)] + [(60.0 + i, 1, ["car", "truck", "bus"][i % 3])
                                                                        for i in range(10)] + [(75.0, 1, "ambulance")])
TWO = [(i * 6.0, 1, "truck") for i in range(3)] + [(25.0, 1, "ambulance")] + [(i * 6.0, -1, "bus") for i in range(3)] + [(25.0, -1, "ambulance")]


class TestAmbulance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)

    def run_sim(self, sched, **kw):
        p = SimParams(mode="v2v_rsu", rsu_s=RSU, min_warn_m=200.0, queue_gap_m=200.0, duration_s=4800, **kw)
        s = Sim(self.road, PO, p, schedule=list(sched))
        v, m, S = s.run()
        a = v[v.vtype == "ambulance"]
        return s, S, [(r.t_exit - r.t_arrive) if r.state == "done" else float("inf") for r in a.itertuples()]

    def test_off_is_unchanged(self):
        a = Sim(self.road, PO, SimParams(mode="v2v_rsu", rsu_s=RSU, duration_s=1500), schedule=list(QUEUE)).run()[2]
        b = Sim(self.road, PO, SimParams(mode="v2v_rsu", rsu_s=RSU, duration_s=1500, ambulance_priority=False),
                schedule=list(QUEUE)).run()[2]
        self.assertEqual(a, b)

    def test_behind_slow_queue_is_faster_and_safe(self):
        _, S0, t0 = self.run_sim(QUEUE)
        s, S1, t1 = self.run_sim(QUEUE, ambulance_priority=True)
        self.assertEqual(S1["collisions"], 0)
        self.assertLess(t1[0], t0[0])
        self.assertTrue(any(e["kind"] == "make_way" for e in s.amb_log))

    def test_back_of_busy_queue_extreme(self):
        _, S0, t0 = self.run_sim(BUSY)
        s, S1, t1 = self.run_sim(BUSY, ambulance_priority=True, entry_turns=True, lookahead=True)
        self.assertEqual((S1["collisions"], S1["deadlocks"]), (0, 0))
        self.assertLess(t1[0], t0[0])
        self.assertTrue(any(e["kind"] == "queue_jump" and e["n_ahead"] >= 1 for e in s.amb_log))

    def test_two_ambulances_and_chains_check(self):
        s, S, t = self.run_sim(TWO, ambulance_priority=True)
        self.assertEqual(S["collisions"], 0)
        self.assertTrue(all(x < float("inf") for x in t))                     # both get through
        self.assertTrue(s.amb_log)
        for e in s.amb_log:
            st = PV.amb_chain(s, e)
            ok, probs = PV.check_amb_chain(st, s, e)
            self.assertTrue(ok, (probs, st))
            line = VO.lines_from(amb=[(e["t"], " ".join(st))], max_n=0)[0]
            self.assertTrue(line[3], line)
        e = next(x for x in s.amb_log if x["kind"] in ("make_way", "oncoming_wait"))
        self.assertFalse(PV.check_amb_chain(PV.amb_chain(s, e) + ["It was 9999 m."], s, e)[0])

    def test_no_pullout_reachable(self):
        none = pd.DataFrame(columns=["id", "s_start_m", "s_end_m", "length_m"])
        s = Sim(self.road, none, SimParams(mode="v2v_rsu", rsu_s=RSU, duration_s=3000, ambulance_priority=True),
                schedule=[(0.0, 1, "truck"), (5.0, 1, "ambulance")])
        v, m, S = s.run()
        self.assertEqual(S["collisions"], 0)                                   # nothing to pull into: it just follows
        self.assertFalse(any(e["kind"] == "make_way" for e in s.amb_log))


if __name__ == "__main__":
    unittest.main()
