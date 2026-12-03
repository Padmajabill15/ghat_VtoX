"""Fuel and nearby-places tests. Run:  python -m unittest tests.test_fuel -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ghat import anim, fuel, pois  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from test_diversion import NO_PO, SCHED  # noqa: E402
from test_sim import make_segments, write_road  # noqa: E402


def sloped_road(n=800, grade=8.0):
    """Straight 4 km road climbing at `grade` % with lat/lon, for fuel tests."""
    df = make_segments(n)
    df["z_m"] = df.s_m * grade / 100
    df["lat"], df["lon"] = 13.0 + df.s_m / 111_000, 75.0
    return load_road(write_road(df), verbose=False)


class TestFuel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.road = sloped_road()

    def test_uphill_costs_more_than_downhill_and_flat(self):
        self.assertGreater(fuel.litres_per_km("car", 8), fuel.litres_per_km("car", 0))
        self.assertLess(fuel.litres_per_km("car", -8), fuel.litres_per_km("car", 0))
        self.assertGreaterEqual(fuel.litres_per_km("car", -50), fuel.DOWN_MIN / fuel.FUEL["car"]["kmpl"] - 1e-12)

    def test_need_and_range(self):
        m = fuel.FuelModel(self.road)
        up, down = m.need_to_end("truck", 1, 0.0), m.need_to_end("truck", -1, self.road.length)
        self.assertGreater(up, down)
        self.assertAlmostEqual(m.range_km("truck", 1, 0.0, up), self.road.length / 1000, delta=0.05)
        cup = m.need_to_end("car", 1, 0.0)
        self.assertAlmostEqual(m.range_km("car", 1, 0.0, cup + 1.0) - self.road.length / 1000, 1.0 * 15.0, delta=0.1)
        self.assertLess(m.range_km("truck", 1, 0.0, up / 2), self.road.length / 1000)
        self.assertEqual(m.range_km("car", 1, 0.0, 0.0), 0.0)

    def test_attach_keeps_results_and_warns(self):
        def run(record):
            s = Sim(self.road, NO_PO, SimParams(duration_s=900), schedule=list(SCHED))
            if record:
                fuel.attach(s, start_pct={0: 0.2, 1: 100.0})
            return s, s.run()
        _, (v1, m1, s1) = run(False)
        s, (v2, m2, s2) = run(True)
        self.assertEqual(s1, s2)
        pd.testing.assert_frame_equal(v1, v2)
        kinds = {n["kind"] for n in s.fuel_notices if n["vid"] == 0}
        self.assertIn("fuel_entry", kinds)                     # 0.2 % of a tank cannot climb 4 km
        t = fuel.fuel_table(s, v2)
        r1 = t[t.vehicle.str.endswith("#1")].iloc[0]
        self.assertAlmostEqual(r1.start_l - r1.used_l, r1.left_l, delta=0.02)
        self.assertTrue((t.used_l >= 0).all())
        self.assertGreater(t.idling_l.sum(), 0)                 # the stand-off is spent idling

    def test_cartoon_payload_carries_notes_and_places(self):
        s = Sim(self.road, NO_PO, SimParams(duration_s=300), schedule=list(SCHED)[:4])
        anim.attach(s)
        p = pois.parse({"elements": [{"type": "node", "id": 1, "lat": 13.0 + 1000 / 111_000, "lon": 75.003,
                                      "tags": {"amenity": "fuel", "name": "Sample fuel"}}]}, self.road.df)
        fuel.attach(s, start_pct={0: 0.2}, pois=p)
        v, m, _ = s.run()
        d = anim.payload(s, v, m, pois=p)
        self.assertEqual(d["pois"][0]["cat"], "fuel")
        self.assertTrue(any(n["kind"] == "fuel_entry" for n in d["notes"]))


class TestPois(unittest.TestCase):
    def setUp(self):
        self.road = sloped_road()

    def test_parse(self):
        lat0 = 13.0
        data = {"elements": [
            {"type": "node", "id": 1, "lat": lat0 + 2000 / 111_000, "lon": 75.004, "tags": {"amenity": "fuel", "brand": "IndianOil"}},
            {"type": "way", "id": 2, "center": {"lat": lat0 + 500 / 111_000, "lon": 75.002}, "tags": {"tourism": "viewpoint", "name": "View A"}},
            {"type": "node", "id": 3, "lat": lat0, "lon": 75.0, "tags": {"shop": "bakery", "name": "Not a POI"}},
            {"type": "node", "id": 4, "lat": lat0 + 0.5, "lon": 75.0, "tags": {"natural": "waterfall", "name": "Too far"}},
            {"type": "node", "id": 5, "lat": lat0 + 3000 / 111_000, "lon": 75.0, "tags": {"natural": "waterfall"}}]}
        p = pois.parse(data, self.road.df, 5000)
        self.assertEqual(list(p.columns), pois.COLS)
        self.assertEqual(sorted(p.category), ["fuel", "tourist", "tourist"])
        f = p[p.category == "fuel"].iloc[0]
        self.assertEqual(f["name"], "IndianOil fuel station")
        self.assertAlmostEqual(f.s_m, 2000, delta=10)
        self.assertAlmostEqual(f.dist_road_m, 434, delta=15)
        self.assertIn("(unnamed waterfall)", set(p.name))
        self.assertIn('"amenity"="fuel"', pois.query((12, 74, 13, 75)))

    def test_nearest(self):
        p = pd.DataFrame([dict(name="F", kind="fuel station", category="fuel", lat=0, lon=0, s_m=3000.0, dist_road_m=100.0)])
        r, along, signed = fuel.nearest(p, 1000.0, category="fuel", d=-1)
        self.assertEqual((r["name"], along), ("F", 2100.0))
        self.assertLess(signed, 0)                              # behind a downhill (-1) vehicle at 1 km


if __name__ == "__main__":
    unittest.main()
