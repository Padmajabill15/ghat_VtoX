"""Simulator tests. Run:  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.pullouts import choose_pullouts  # noqa: E402
from ghat.sim import Sim, SimParams, Vehicle  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402


def make_segments(n=200, blind_from=None, blind_to=None, vis=250.0):
    """Synthetic straight road, 5 m segments; optional blind stretch [blind_from, blind_to) in metres."""
    s = np.arange(n) * 5.0
    vf = np.full(n, vis)
    blind = np.zeros(n, bool)
    if blind_from is not None:
        m = (s >= blind_from) & (s < blind_to)
        vf[m] = 20.0
        blind[m] = True
    return pd.DataFrame({
        "s_m": s, "curvature_1pm": 0.0, "gradient_pct": 0.0, "asd_fwd_m": vf, "asd_bwd_m": vf.copy(),
        "required_m": 60.0, "blind": blind,
    })


def write_road(df):
    d = Path(tempfile.mkdtemp())
    df.to_csv(d / "segments.csv", index=False)
    return d


class TestSimRoad(unittest.TestCase):
    def test_load_and_cut(self):
        road = load_road(write_road(make_segments(200)), to_km=0.5, verbose=False)
        self.assertEqual(road.length, 500.0)
        self.assertEqual(int(road.idx(12.0)), 2)

    def test_missing_column(self):
        d = write_road(make_segments(10).drop(columns=["blind"]))
        with self.assertRaises(ValueError):
            load_road(d, verbose=False)


class TestPullouts(unittest.TestCase):
    def test_avoids_blind_and_respects_spacing(self):
        road = load_road(write_road(make_segments(400, blind_from=500, blind_to=800)), verbose=False)
        p = choose_pullouts(road, min_len_m=15, min_spacing_m=300)
        self.assertGreater(len(p), 2)
        for _, r in p.iterrows():
            self.assertFalse((r.s_start_m < 800) and (r.s_end_m > 500))   # no overlap with blind stretch
        self.assertTrue((p.s_start_m.diff().dropna() >= 300).all())

    def test_too_short_run_rejected(self):
        road = load_road(write_road(make_segments(20, blind_from=10, blind_to=100)), verbose=False)
        self.assertEqual(len(choose_pullouts(road, min_len_m=15)), 0)   # only a 10 m clear run


def straight_sim(schedule=None, blind_from=None, blind_to=None, **kw):
    road = load_road(write_road(make_segments(201, blind_from, blind_to)), verbose=False)   # 1000 m
    return Sim(road, choose_pullouts(road), SimParams(**kw), schedule=schedule)


class TestSimBaseline(unittest.TestCase):
    def test_truck_cannot_use_short_pullout(self):
        sim = straight_sim()
        car, truck = (Vehicle(0, "car", 1, 0, 0, 4.5, 1.5, False), Vehicle(1, "truck", 1, 0, 0, 10, 0.6, True))
        po = dict(id=1, a=0, b=15, length=15, occ=None, end=False)
        self.assertTrue(sim.usable(car, po))
        self.assertFalse(sim.usable(truck, po))
        po["occ"] = 0
        self.assertFalse(sim.usable(car, po))   # one vehicle at a time

    def test_two_cars_visible_straight_no_collision(self):
        sim = straight_sim([(0, 1, "car"), (0, -1, "car")], duration_s=900)
        veh, meet, s = sim.run()
        self.assertEqual(s["meetings"], 1)
        self.assertEqual(s["collisions"], 0)
        self.assertEqual(s["near_misses"], 0)
        self.assertEqual(s["vehicles_done"], 2)

    def test_same_seed_same_result(self):
        a = straight_sim(duration_s=1200, arrival_rate_vph=40, seed=7).run()
        b = straight_sim(duration_s=1200, arrival_rate_vph=40, seed=7).run()
        self.assertEqual(a[2], b[2])
        pd.testing.assert_frame_equal(a[0], b[0])

    def test_blind_bend_gives_near_miss(self):
        sim = straight_sim([(0, 1, "car"), (0, -1, "car")], blind_from=300, blind_to=700, duration_s=600)
        _, meet, s = sim.run()
        self.assertGreaterEqual(s["near_misses"], 1)
        self.assertTrue(meet.blind.iloc[0])


if __name__ == "__main__":
    unittest.main()


class TestWarningModes(unittest.TestCase):
    def two_cars(self, **kw):
        return straight_sim([(0, 1, "car"), (0, -1, "car")], blind_from=300, blind_to=700, duration_s=600, **kw)

    def test_radio_blocked_by_blind_unless_rsu(self):
        sim = self.two_cars(mode="v2v_no_rsu")
        a = Vehicle(0, "car", 1, 0, 320.0, 4.5, 1.5, False)
        b = Vehicle(1, "car", -1, 0, 520.0, 4.5, 1.5, False)
        self.assertFalse(sim.knows(a, b, 200.0))                      # blind stretch in between
        sim = self.two_cars(mode="v2v_rsu", rsu_s=(500.0,))
        self.assertTrue(sim.knows(a, b, 200.0))

    def test_cautious_slower_in_blind_stretch(self):
        normal, cautious = self.two_cars(), self.two_cars(mode="cautious")
        self.assertLess(cautious.prof[("car", 1)][100], normal.prof[("car", 1)][100])   # s = 500 m

    def test_rsu_prevents_blind_collision(self):
        _, _, s = self.two_cars(mode="v2v_rsu", rsu_s=(500.0,)).run()
        self.assertEqual(s["collisions"], 0)
        self.assertEqual(s["near_misses"], 0)


class TestPriority(unittest.TestCase):
    def test_every_rule_marked_unverified(self):
        from ghat.priority import load_rules
        for name, r in load_rules()["rules"].items():
            self.assertEqual(r["status"], "unverified vs IRC:SP:48", name)

    def setup_pair(self, a_type="car", b_type="car"):
        sim = straight_sim(mode="v2v_rsu", priority=True)            # synthetic road: +1 is uphill
        a = Vehicle(0, a_type, 1, 0, 500.0, 4.5, 1.5, False, state="drive")
        b = Vehicle(1, b_type, -1, 0, 520.0, 4.5, 1.5, False, state="drive")
        sim.vehicles = [a, b]
        return sim, a, b

    def test_downhill_yields_to_uphill(self):
        sim, a, b = self.setup_pair()
        self.assertIs(sim.rule(a, b)[0], b)

    def test_ambulance_never_yields(self):
        sim, a, b = self.setup_pair(a_type="car", b_type="ambulance")
        self.assertIs(sim.rule(a, b)[0], a)

    def test_same_seed_same_result_with_priority(self):
        a = straight_sim(duration_s=900, arrival_rate_vph=40, seed=3, mode="v2v_rsu", priority=True).run()[2]
        b = straight_sim(duration_s=900, arrival_rate_vph=40, seed=3, mode="v2v_rsu", priority=True).run()[2]
        self.assertEqual(a, b)


class TestAllModesDeterministic(unittest.TestCase):
    def test_same_seed_identical_in_all_modes(self):
        from ghat.sim import MODES
        for mode in MODES:
            runs = [straight_sim(blind_from=300, blind_to=700, duration_s=900, arrival_rate_vph=40, seed=5,
                                 mode=mode, rsu_s=(500.0,)).run() for _ in range(2)]
            with self.subTest(mode=mode):
                self.assertEqual(runs[0][2], runs[1][2])
                pd.testing.assert_frame_equal(runs[0][0], runs[1][0])
                pd.testing.assert_frame_equal(runs[0][1], runs[1][1])


class TestRule2(unittest.TestCase):
    def test_rule2_never_picks_infeasible_pullout(self):
        picks = []

        class Checked(Sim):
            def rule(self, a, b):
                c = super().rule(a, b)
                if c is not None:
                    y, po, rev = c
                    o = b if y is a else a
                    ok = any(p["id"] == po["id"] and r == rev for _, p, r in self.options(y, o))
                    picks.append(ok)
                return c

        road = load_road(write_road(make_segments(201, 300, 400)), verbose=False)
        for seed in (1, 2, 3):
            sim = Checked(road, choose_pullouts(road), SimParams(
                mode="v2v_rsu", priority=True, who_yields="rule2", seed=seed, duration_s=900,
                arrival_rate_vph=40, rsu_s=(350.0,)))
            sim.run()
        self.assertGreater(len(picks), 0)
        self.assertTrue(all(picks))

    def test_default_unchanged_label(self):
        self.assertEqual(straight_sim(mode="v2v_rsu", priority=True).mode, "v2v_rsu+priority")
        self.assertEqual(straight_sim(mode="v2v_rsu", priority=True, who_yields="rule2").mode, "v2v_rsu+priority+rule2")
