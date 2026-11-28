"""IRC passing places, keep_left rule and AI rewording. Run:  python -m unittest tests.test_irc_keepleft_ai -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat.explain import explain, paraphrase, validate  # noqa: E402
from ghat.priority import Priority, load_rules  # noqa: E402
from ghat.pullouts import irc_pullouts  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_explain import row  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402


def po_df(rows, left_of=None):
    df = pd.DataFrame(rows, columns=["s_start_m", "s_end_m"])
    df["length_m"] = df.s_end_m - df.s_start_m
    df.insert(0, "id", range(1, len(df) + 1))
    if left_of is not None:
        df["left_of"] = left_of
    return df


class TestIRC(unittest.TestCase):
    def test_spacing_and_hairpins(self):
        road = load_road(write_road(make_segments(800)), verbose=False)      # 4 km, no pull-outs
        hp = pd.DataFrame({"s_start_m": [1000.0], "s_end_m": [1040.0]})
        po = irc_pullouts(road, po_df([]), hp)
        mids = sorted([0.0] + list(po.s_mid_m) + [road.length])
        self.assertLessEqual(max(b - a for a, b in zip(mids, mids[1:])), 500.0)   # >= 2 per km
        self.assertTrue(((po.s_start_m <= 1020) & (po.s_end_m >= 1020)).any())     # bay at the hairpin
        self.assertTrue(po.irc_added.all())
        self.assertEqual(list(po.id), list(range(1, len(po) + 1)))
        Sim(road, po, SimParams(duration_s=60)).run()                              # usable by the simulator


class TestKeepLeft(unittest.TestCase):
    def test_side_from_column_or_alternating(self):
        road = load_road(write_road(make_segments(200)), verbose=False)
        s = Sim(road, po_df([(100, 130), (400, 430)]))
        self.assertEqual([p["left_of"] for p in s.po[:2]], [1, -1])
        s = Sim(road, po_df([(100, 130), (400, 430)], left_of=[-1, -1]))
        self.assertEqual([p["left_of"] for p in s.po[:2]], [-1, -1])

    def test_rule_is_on_and_ordered(self):
        pr = Priority(load_rules())
        self.assertIn("keep_left", pr.order)
        self.assertLess(pr.order.index("keep_left"), pr.order.index("nearer_to_pullout_yields"))


ROW = row()   # same sample meeting as tests/test_explain.py; rule v2 says B_behind


class TestParaphrase(unittest.TestCase):
    def setUp(self):
        self.steps = explain(ROW, "B_behind")

    def test_good_ai_text_is_used(self):
        good = " ".join(s["text"] for s in self.steps)
        self.assertTrue(validate(good, ROW, "B_behind")[0])
        text, src, _ = paraphrase(self.steps, ROW, "B_behind", llm=lambda p: good)
        self.assertEqual(src, "ai")

    def test_bad_ai_text_falls_back(self):
        text, src, probs = paraphrase(self.steps, ROW, "B_behind", llm=lambda p: "A gives way and waits 999 m away.")
        self.assertEqual(src, "template")
        self.assertTrue(probs)

    def test_no_server_falls_back(self):
        def down(p):
            raise ConnectionError("no ollama")
        text, src, probs = paraphrase(self.steps, ROW, "B_behind", llm=down)
        self.assertEqual(src, "template")
        self.assertIn("not reachable", probs[0])


if __name__ == "__main__":
    unittest.main()
