"""Explanation / decision tests. Run:  python -m unittest tests.test_explain -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.dataset import ACTIONS  # noqa: E402
from ghat.explain import decide, decide_frame, decide_v1, explain, trust_check, validate  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "datasets" / "meetings.csv"


def row(**kw):
    r = dict(a_type="car", b_type="car", a_heavy=0, b_heavy=0, a_speed=5.0, b_speed=6.0, gap_m=120.0,
             a_vis=80.0, b_vis=90.0, blind_between=1, blind_mid=0,
             a_po_ahead_m=60.0, a_po_behind_m=90.0, b_po_ahead_m=100.0, b_po_behind_m=30.0,
             feasible_A_ahead=1, feasible_A_behind=1, feasible_B_ahead=1, feasible_B_behind=1)
    r.update(kw)
    return r


class TestExplain(unittest.TestCase):
    def test_decision_always_feasible_on_data(self):
        df = pd.read_csv(DATA)
        act, _ = decide_frame(df)
        for a, (_, r) in zip(act, df.iterrows()):
            if r.n_actions == 0:
                self.assertIsNone(a)
            else:
                self.assertIn(a, ACTIONS)
                self.assertEqual(r[f"feasible_{a}"], 1)

    def test_none_when_nothing_feasible(self):
        r = row(feasible_A_ahead=0, feasible_A_behind=0, feasible_B_ahead=0, feasible_B_behind=0)
        self.assertIsNone(decide(r))
        self.assertIsNone(explain(r, None)[0]["data"]["action"])

    def test_ambulance_goes_first(self):
        self.assertEqual(decide(row(a_type="ambulance"))[0], "B")
        self.assertEqual(decide(row(b_type="ambulance", a_heavy=1))[0], "A")
        # the ambulance yields only if the other cannot
        self.assertEqual(decide(row(a_type="ambulance", feasible_B_ahead=0, feasible_B_behind=0))[0], "A")

    def test_rule_text_names_the_yielder(self):
        # ambulance is A (uphill): B yields, and the text must say so
        r = row(a_type="ambulance")
        a = decide(r)
        steps = explain(r, a)
        self.assertEqual(a[0], "B")
        self.assertIn("so B gives way", steps[3]["text"])
        self.assertIn("an ambulance", steps[0]["text"])
        self.assertTrue(validate(steps, r, a)[0])
        bad = [dict(s) for s in steps]
        bad[3] = dict(bad[3], text="The ambulance goes first, so A gives way.")
        ok, problems = validate(bad, r, a)
        self.assertFalse(ok)
        self.assertTrue(any("gives way" in p for p in problems))

    def test_heavy_uphill_keeps_going(self):
        self.assertEqual(decide(row(a_heavy=1, a_type="truck", a_po_behind_m=1.0))[0], "B")
        self.assertEqual(decide(row(b_heavy=1, b_type="truck"))[0], "B")   # v2: downhill yields even if heavy

    def test_v2_downhill_yields_behind_first(self):
        self.assertEqual(decide(row()), "B_behind")
        self.assertEqual(decide(row(b_po_behind_m=900.0, b_po_ahead_m=1.0)), "B_behind")   # behind even if slower
        self.assertEqual(decide(row(feasible_B_behind=0)), "B_ahead")
        self.assertEqual(decide(row(feasible_B_behind=0, feasible_B_ahead=0)), "A_behind")  # B stuck: A yields
        self.assertEqual(decide(row(feasible_B_behind=0, feasible_B_ahead=0, feasible_A_behind=0)), "A_ahead")

    def test_v1_shorter_time_yields(self):
        self.assertEqual(decide_v1(row(b_po_behind_m=900.0, b_po_ahead_m=900.0)), "A_behind")

    def test_validator_accepts_template_and_catches_changes(self):
        r = row()
        act = decide(r)
        steps = explain(r, act)
        self.assertEqual(validate(steps, r, act), (True, []))
        self.assertFalse(validate(steps, r, "A_behind")[0])             # decision changed
        bad = [dict(s) for s in steps]
        bad[4] = {"step": "decision", "data": {"action": "A_behind"},
                  "text": "A waits in the pull-out behind, 60 s away."}
        self.assertFalse(validate(bad, r, act)[0])
        self.assertFalse(validate("B waits in the pull-out ahead.", row(feasible_B_ahead=0), "B_behind")[0])
        self.assertFalse(validate("Wait 77 s.", r, act)[0])             # invented number
        self.assertTrue(validate("B waits in the pull-out behind.", r, act)[0])

    def test_explain_rejects_infeasible_action(self):
        with self.assertRaises(ValueError):
            explain(row(feasible_A_ahead=0), "A_ahead")

    def test_trust_check(self):
        base = {"pos_m": 100.0, "speed_kmh": 30.0, "t": 995.0}
        cases = [({}, True), ({"pos_m": -5}, False), ({"pos_m": 8000}, False), ({"offset_m": 40}, False),
                 ({"speed_kmh": 101}, False), ({"speed_kmh": 100}, True), ({"speed_kmh": -1}, False),
                 ({"t": 989.0}, False), ({"t": 991.0}, True), ({"pos_m": float("nan")}, False)]
        for msg, ok in cases:
            self.assertIs(trust_check({**base, **msg}, 7300.0, now=1000.0)[0], ok, msg)
        self.assertFalse(trust_check({"pos_m": 1.0}, 7300.0, now=1000.0)[0])    # missing fields


if __name__ == "__main__":
    unittest.main()
