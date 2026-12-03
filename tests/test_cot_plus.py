"""More chain-of-thought tests (no Ollama needed). Run:  python -m unittest tests.test_cot_plus -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat import cot_plus as C  # noqa: E402
from ghat.explain import decide  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_diversion import NO_PO, SCHED  # noqa: E402
from test_explain import row  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402


class TestIncidentChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = load_road(write_road(make_segments(1200)), verbose=False)

    def test_deadlock_chain_checked_and_replay(self):
        p = SimParams(duration_s=900)
        s = Sim(self.road, NO_PO, p, schedule=list(SCHED))
        C.attach_entry(s)
        v, m, _ = s.run()
        inc = C.incidents(s)
        self.assertTrue(inc and inc[0][2] == "deadlock")
        a, b, _ = inc[0]
        hp = pd.DataFrame({"s_start_m": [2000.0, 4000.0], "s_end_m": [2040.0, 4040.0]})
        cf = C.replay(self.road, NO_PO, hp, p, SCHED, "irc")
        steps, _ = C.incident_chain(s, a, b, cf, "irc")
        ok, probs = C.check_incident_chain(steps, s, a, b, cf)
        self.assertTrue(ok, probs)
        self.assertIn("IRC:52", steps[-1])
        bad = steps[:-1] + [steps[-1].rsplit(":", 1)[0] + ": collision."]
        self.assertFalse(C.check_incident_chain(bad, s, a, b, cf)[0])        # wrong replay outcome is caught
        self.assertFalse(C.check_incident_chain(steps + ["It was 777 m."], s, a, b, cf)[0])

    def test_entry_advice_every_vehicle(self):
        s = Sim(self.road, NO_PO, SimParams(duration_s=900), schedule=list(SCHED))
        C.attach_entry(s)
        v, _, _ = s.run()
        t = C.entry_table(s, v)
        self.assertEqual(len(t), len(v))
        self.assertTrue(set(t.decision) <= {"ENTER", "ENTER SLOWLY", "WAIT", "TAKE THE OTHER ROUTE", "REFUEL FIRST"})
        self.assertIn("TAKE THE OTHER ROUTE", set(t.decision))               # the long-jam schedule diverts vehicles
        div = set(v[v.state == "diverted"].vid)
        told = {e["vid"] for e in s.entry if e["decision"] == "TAKE THE OTHER ROUTE"}
        self.assertEqual(told, div)
        ok, probs = C.check_entry(s, v)
        self.assertTrue(ok, probs)
        s.entry[0]["steps"].insert(0, "joining now puts this vehicle 2.50 km behind it, within the 2.00 km limit.")
        self.assertFalse(C.check_entry(s, v)[0])                               # a wrong comparison is caught


class TestWitness(unittest.TestCase):
    W = [dict(wid=f"R{i}", pos=i * 300.0, kind="rsu") for i in range(30)]

    def test_honest_ghost_unverified(self):
        ok, why, _ = C.corroborate(3000, C.witness_readings(3000, self.W))
        self.assertEqual((ok, why), (True, "ok"))
        ok, why, _ = C.corroborate(3000, C.witness_readings(6000, self.W))
        self.assertEqual((ok, why), (False, "ghost vehicle"))
        ok, why, _ = C.corroborate(3000, C.witness_readings(3250, self.W))
        self.assertFalse(ok)                                                    # heard, but from the wrong place
        ok, why, _ = C.corroborate(20000, C.witness_readings(20000, self.W))
        self.assertEqual((ok, why), (True, "unverified"))

    def test_sybil(self):
        r = C.witness_readings(4100, self.W, np.random.default_rng(0))
        msgs = [dict(id=f"S{k}", claim_pos=c, readings=r) for k, c in enumerate([4100, 4450, 3700])]
        msgs.append(dict(id="H", claim_pos=1500, readings=C.witness_readings(1500, self.W, np.random.default_rng(1))))
        g = C.sybil_groups(msgs)
        self.assertEqual(len(g), 1)
        self.assertEqual(sorted(g[0][0]), ["S0", "S1", "S2"])
        self.assertAlmostEqual(C.locate(C.witness_readings(2222, self.W)), 2222, delta=1)


class TestWhyNot(unittest.TestCase):
    def test_every_other_option_explained_and_checked(self):
        for r in (row(), row(a_type="ambulance"), row(feasible_B_behind=0, b_po_behind_m=float("nan"))):
            items = C.why_not(r)
            ok, probs = C.check_why_not(items, r)
            self.assertTrue(ok, probs)
            self.assertEqual(len(items), 3)
            self.assertNotIn(decide(r), {i["action"] for i in items})

    def test_ambulance_reason(self):
        txt = " ".join(i["text"] for i in C.why_not(row(a_type="ambulance")))
        self.assertIn("the ambulance goes first", txt)


if __name__ == "__main__":
    unittest.main()
