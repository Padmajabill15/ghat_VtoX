"""Statistics / alert tests. Run:  python -m unittest tests.test_alerts -v"""
import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.alerts import alerts, stats  # noqa: E402

VEH = pd.DataFrame(dict(vid=[0, 1, 2], vtype=["car", "truck", "bus"], uphill=[True, False, True]))


def meet(**kw):
    row = dict(a=0, b=1, t=100.0, s_m=3000.0, blind=True, gap_m=40.0, near_miss=False, collision=False,
               deadlock=False, yielder=math.nan, warned_before=False, t_contact=math.nan,
               t_deadlock_warn=math.nan, t_deadlock=math.nan)
    row.update(kw)
    return pd.DataFrame([row])


class TestAlerts(unittest.TestCase):
    def test_empty(self):
        s = stats(pd.DataFrame(), VEH)
        self.assertEqual((s["collisions"], s["vehicles_collided"], s["deadlocks"]), (0, 0, 0))
        self.assertEqual(alerts(pd.DataFrame(columns=["a"]), VEH), [])

    def test_collision_counts_vehicles_and_lead_time(self):
        m = meet(collision=True, near_miss=True, warned_before=True, t_contact=103.0)
        s = stats(m, VEH)
        self.assertEqual((s["collisions"], s["vehicles_collided"], s["collisions_warned"]), (1, 2, 1))
        self.assertEqual(s["mean_warning_lead_s"], 3.0)
        a = alerts(m, VEH)[0]
        self.assertEqual(a["kind"], "collision")
        self.assertIn("NO VEHICLE SHOULD MOVE", a["action"])
        self.assertIn("3 s before contact", a["detail"])

    def test_unwarned_collision(self):
        m = meet(collision=True, near_miss=True, t_contact=101.0)
        s = stats(m, VEH)
        self.assertEqual((s["collisions_warned"], s["collisions_unwarned"]), (0, 1))
        self.assertIn("Neither driver", alerts(m, VEH)[0]["detail"])

    def test_deadlock_warning_then_deadlock(self):
        w = meet(t_deadlock_warn=160.0)
        self.assertEqual(alerts(w, VEH)[0]["kind"], "deadlock_warning")
        self.assertEqual(stats(w, VEH)["deadlock_warnings"], 1)
        d = meet(deadlock=True, t_deadlock_warn=160.0, t_deadlock=280.0)
        self.assertEqual(alerts(d, VEH)[0]["kind"], "deadlock")
        self.assertEqual(stats(d, VEH)["deadlocks"], 1)

    def test_near_miss_names_yielder_and_order(self):
        m = pd.concat([meet(near_miss=True, yielder=1.0), meet(collision=True, near_miss=True, t_contact=102.0)],
                      ignore_index=True)
        out = alerts(m, VEH)
        self.assertEqual([o["kind"] for o in out], ["collision", "near_miss"])
        self.assertIn("truck #1", out[1]["action"])

    def test_old_logs_without_new_columns(self):
        m = meet(collision=True, near_miss=True).drop(columns=["warned_before", "t_contact", "t_deadlock_warn", "t_deadlock"])
        self.assertEqual(stats(m, VEH)["collisions"], 1)
        self.assertEqual(alerts(m, VEH)[0]["kind"], "collision")




class TestDriverWarnings(unittest.TestCase):
    def test_warning_has_distance_time_and_action(self):
        from ghat.alerts import driver_warnings
        m = meet(warned_before=True, gap_m=60.0, closing_mps=10.0, stop_sum_m=40.0, yielder=1.0)
        w = driver_warnings(m, VEH)[0]
        self.assertIn("60 m", w["headline"])
        self.assertAlmostEqual(w["ttc_s"], 6.0)
        self.assertFalse(w["too_late"])
        self.assertIn("truck #1", w["action"])

    def test_too_late_and_unwarned(self):
        from ghat.alerts import driver_warnings
        w = driver_warnings(meet(warned_before=True, gap_m=33.0, closing_mps=12.5, stop_sum_m=90.0), VEH)[0]
        self.assertTrue(w["too_late"])
        self.assertIn("Too late", w["message"])
        self.assertEqual(driver_warnings(meet(warned_before=False), VEH), [])
        self.assertEqual(driver_warnings(meet().drop(columns=["warned_before"]), VEH), [])


if __name__ == "__main__":
    unittest.main()
