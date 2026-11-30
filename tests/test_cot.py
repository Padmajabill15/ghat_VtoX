"""Chain-of-thought tests (stand-in models; no Ollama needed). Run:  python -m unittest tests.test_cot -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat.cot import (check_chain, check_diversion_chain, chain_from_rule, cot_decide, diversion_chain,  # noqa: E402
                      parse_decision, prompt_for, trust_chain, trust_track)
from ghat.explain import decide  # noqa: E402
from test_explain import row  # noqa: E402

R = row(a_type="truck", a_heavy=1, b_type="car")       # rule v2: B_behind


class TestDecisionChain(unittest.TestCase):
    def test_prompt_lists_only_usable_options(self):
        p, opts = prompt_for(row(feasible_A_ahead=0, a_po_ahead_m=float("nan")), "rules")
        self.assertNotIn("A_ahead", opts)
        self.assertIn("DECISION:", p)

    def test_parse(self):
        self.assertEqual(parse_decision("...\nDECISION: **b_Behind**"), "B_behind")
        self.assertIsNone(parse_decision("I think A should wait"))

    def test_faithful_chain_passes(self):
        t = chain_from_rule(R)
        self.assertEqual(parse_decision(t), decide(R))
        self.assertTrue(check_chain(t, R, parse_decision(t))[0])

    def test_step_numbers_are_not_invented_numbers(self):
        t = chain_from_rule(R).replace("A is a", "1. A is a", 1)
        self.assertTrue(check_chain(t, R, decide(R))[0])

    def test_bad_chains_rejected(self):
        t = chain_from_rule(R)
        self.assertFalse(check_chain(t.replace("The gap is", "The gap is 4321 m;"), R, "B_behind")[0])
        self.assertFalse(check_chain(t.replace("so B gives way", "so A gives way"), R, "B_behind")[0])
        self.assertFalse(check_chain("no decision", R, None)[0])

    def test_self_consistency_majority_and_fallback(self):
        good = chain_from_rule(R)
        res = cot_decide(R, lambda _p: good, k=3)
        self.assertEqual((res["source"], res["action"], res["agreement"]), ("ai", "B_behind", 1.0))
        seq = iter([good, "nothing", "nothing"])
        res = cot_decide(R, lambda _p: next(seq), k=3)
        self.assertEqual(res["source"], "rule: models disagree")
        self.assertEqual(res["action"], decide(R))

    def test_unreachable_model_falls_back(self):
        def down(_p):
            raise ConnectionError("no server")
        res = cot_decide(R, down, k=3)
        self.assertEqual(res["source"], "rule: no valid chain")
        self.assertIn("not reachable", res["chains"][0]["problems"][0])


class TestTrustChain(unittest.TestCase):
    def msg(self, pos, spd, t):
        return {"pos_m": pos, "speed_kmh": spd, "t": t, "offset_m": 0.0}

    def test_honest_sequence_accepted(self):
        ms = [self.msg(100 + 8.33 * i, 30, 1000 + i) for i in range(6)]
        self.assertTrue(all(r[0] for r in trust_track(ms, 5000)))

    def test_attacks(self):
        prev = self.msg(100, 30, 1000)
        self.assertEqual(trust_chain(self.msg(700, 30, 1002), prev, 5000)[1], "position jump")
        self.assertEqual(trust_chain(self.msg(117, 95, 1002), prev, 5000)[1], "speed does not match movement")
        self.assertEqual(trust_chain(self.msg(100, 30, 1000), prev, 5000)[1], "replayed or out of order")
        self.assertEqual(trust_chain(self.msg(9000, 30, 1002), prev, 5000)[1], "position off the road")
        ok, why, steps = trust_chain(self.msg(117, 30, 1002), prev, 5000, now=1002.5)
        self.assertTrue(ok)
        self.assertTrue(all(s["ok"] for s in steps) and len(steps) >= 6)


class TestDiversionChain(unittest.TestCase):
    def test_chain_and_check(self):
        d = {"vid": 29, "jam_m": 3392.0, "standoff_m": 3581.7}
        steps = diversion_chain(d, 2000.0, 900.0, "car #29")
        self.assertIn("3.39 km is more than the 2.00 km jam limit", " ".join(steps))
        self.assertTrue(check_diversion_chain(steps, d, 2000.0, 900.0)[0])
        self.assertFalse(check_diversion_chain(steps + ["It saves 99 min."], d, 2000.0, 900.0)[0])
        self.assertFalse(check_diversion_chain(steps, dict(d, jam_m=1500.0), 2000.0, 900.0)[0])


if __name__ == "__main__":
    unittest.main()
