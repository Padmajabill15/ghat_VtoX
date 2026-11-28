"""Checks against shapes with known answers. Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat import osm  # noqa: E402
from ghat.blindspots import available_sight, blind_stretches, required_meeting_distance, stopping_distance  # noqa: E402
from ghat.config import DetectionParams  # noqa: E402
from ghat.geometry import compute_geometry, find_hairpins, to_lonlat, to_xy  # noqa: E402
from ghat.synth import make_synthetic_ghat  # noqa: E402

P = DetectionParams()


def lonlat_from_local(xl, yl, z=None):
    x0, y0, epsg = to_xy(np.array([74.55]), np.array([14.50]))
    lon, lat = to_lonlat(x0[0] + xl, y0[0] + yl, epsg)
    return lon, lat, (np.zeros(len(xl)) if z is None else z)


class TestGeometry(unittest.TestCase):
    def test_radius_recovered_on_a_circle(self):
        R = 20.0
        a = np.linspace(0, np.pi, 400)
        lon, lat, z = lonlat_from_local(R * np.cos(a), R * np.sin(a))
        g = compute_geometry(lon, lat, z, P)
        mid = g["radius_m"].iloc[len(g) // 4: 3 * len(g) // 4]
        self.assertAlmostEqual(float(mid.median()), R, delta=0.1 * R)

    def test_gradient_recovered(self):
        n = 600
        lon, lat, z = lonlat_from_local(np.arange(n, dtype=float), np.zeros(n), 0.06 * np.arange(n))
        g = compute_geometry(lon, lat, z, P)
        self.assertAlmostEqual(float(g["gradient_pct"].iloc[20:-20].median()), 6.0, delta=0.2)


class TestSight(unittest.TestCase):
    def test_stopping_distance_flat_30kmh(self):
        # 0.278*30*2.5 + 900/(254*0.38) = 20.85 + 9.32
        self.assertAlmostEqual(float(stopping_distance(30, 0, 2.5, 0.38)), 30.17, delta=0.1)

    def test_downhill_needs_more_distance(self):
        self.assertGreater(float(stopping_distance(30, -6, 2.5, 0.38)),
                           float(stopping_distance(30, 6, 2.5, 0.38)))

    def test_straight_flat_road_is_fully_visible(self):
        n = 400
        lon, lat, z = lonlat_from_local(np.arange(n, dtype=float), np.zeros(n))
        res = available_sight(compute_geometry(lon, lat, z, P), P)
        self.assertTrue((res["asd_fwd_m"] >= P.max_range_m - 1e-6).all())
        self.assertFalse(res["blind"].any())

    def test_bend_sight_matches_formula(self):
        # circle of radius 100, hillside 3 m away: S = sqrt(8*R*m) = 49 m
        R, m = 100.0, 3.0
        a = np.linspace(0, 2 * np.pi * 0.9, 1200)
        lon, lat, z = lonlat_from_local(R * np.cos(a), R * np.sin(a))
        res = available_sight(compute_geometry(lon, lat, z, replace(P, setback_m=m)), replace(P, setback_m=m))
        # skip the first samples and the last ~20 (near the end the view is cut by the road's end)
        mid = res["asd_fwd_h_m"].iloc[5:-20]
        expected = np.sqrt(8 * R * m)
        self.assertAlmostEqual(float(mid.median()), expected, delta=0.12 * expected)

    def test_tight_bend_sight_is_not_rounded_to_5m_steps(self):
        # circle of radius 25, hillside 3 m away. Exact arc length whose chord's
        # mid-ordinate is 3 m: S = 2 R acos(1 - m/R) = 25.3 m. Before the A2 fix the
        # detector rounded up to the next 5 m sample and reported 30 m (19% too long).
        R, m = 25.0, 3.0
        a = np.linspace(0, 2 * np.pi * 0.9, 1200)
        lon, lat, z = lonlat_from_local(R * np.cos(a), R * np.sin(a))
        p = replace(P, setback_m=m)
        res = available_sight(compute_geometry(lon, lat, z, p), p)
        mid = res["asd_fwd_h_m"].iloc[5:-20]
        expected = 2 * R * np.arccos(1 - m / R)
        self.assertAlmostEqual(float(mid.median()), expected, delta=0.05 * expected)

    def test_hairpin_sight_has_no_20m_floor(self):
        # straight + half circle of radius 10 m + straight (a real hairpin size).
        # Exact sight distance with a 3 m setback: 2 R acos(1 - m/R) = 15.9 m.
        # Before the A2 fix every hairpin of radius 6-12 m came out as exactly 20 m.
        R, m = 10.0, 3.0
        leg = np.arange(0, 150.0, 1.0)
        t = np.arange(0, np.pi, 1.0 / R)
        x = np.r_[leg, 150 + R * np.sin(t), 150 - leg]
        y = np.r_[np.zeros_like(leg), R - R * np.cos(t), np.full_like(leg, 2 * R)]
        lon, lat, z = lonlat_from_local(x, y)
        p = replace(P, setback_m=m, use_vertical=False)
        res = available_sight(compute_geometry(lon, lat, z, p), p)
        found = float(res[["asd_fwd_h_m", "asd_bwd_h_m"]].min().min())
        expected = 2 * R * np.arccos(1 - m / R)
        # 2 m tolerance: smoothing widens a 10 m bend to ~10.6 m, which adds ~0.5 m
        self.assertAlmostEqual(found, expected, delta=2.0)

    def test_crest_sight_matches_formula(self):
        # parabolic crest, vertical radius Rv: S = sqrt(2 Rv) (sqrt(he)+sqrt(ho)) at the apex
        Rv = 300.0
        s = np.arange(-300, 300.0, 1.0)
        z = -(s ** 2) / (2 * Rv)
        lon, lat, _ = lonlat_from_local(s + 300, np.zeros_like(s))
        p = replace(P, z_smooth_sigma_m=0.0)
        res = available_sight(compute_geometry(lon, lat, z, p), p)
        expected = np.sqrt(2 * Rv) * 2 * np.sqrt(1.2)
        apex = res["asd_fwd_v_m"].iloc[(len(res) // 2) - 8]  # driver just before the apex
        self.assertAlmostEqual(float(apex), expected, delta=0.25 * expected)


class TestSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.meta = make_synthetic_ghat()
        cls.p = replace(P, z_smooth_sigma_m=8.0)
        cls.geom = compute_geometry(cls.raw["lon"], cls.raw["lat"], cls.raw["elev_m"], cls.p)
        cls.hp = find_hairpins(cls.geom, cls.p)
        cls.res = available_sight(cls.geom, cls.p)

    def test_finds_all_hairpins_in_the_right_place(self):
        truth = self.meta["hairpin_truth_s"]
        self.assertEqual(len(self.hp), len(truth))
        for (a, b), (_, h) in zip(truth, self.hp.iterrows()):
            self.assertLess(abs(0.5 * (a + b) - 0.5 * (h.s_start_m + h.s_end_m)), 15.0)
            self.assertAlmostEqual(h.turn_deg, 180.0, delta=25.0)

    def test_road_never_crosses_itself(self):
        x, y, _ = to_xy(self.raw["lon"].to_numpy(), self.raw["lat"].to_numpy())
        self.assertTrue(LineString(np.c_[x, y]).is_simple)

    def test_hairpins_are_blind_spots(self):
        for a, b in self.meta["hairpin_truth_s"]:
            seg = self.res[(self.res["s_m"] >= a) & (self.res["s_m"] <= b)]
            self.assertGreater(seg["blind"].mean(), 0.9)

    def test_crest_is_flagged_as_vertical_blind_spot(self):
        c = self.meta["crest_s"]
        near = self.res[(self.res["s_m"] > c - 40) & (self.res["s_m"] < c + 40)]
        self.assertTrue(near["blind"].any())
        # the crest sits on a straight, so only the vertical check can be responsible
        self.assertTrue((near["asd_fwd_v_m"] < near["required_m"]).any())
        self.assertTrue((near["asd_fwd_h_m"] >= near["required_m"]).all())
        # Physically: a vehicle climbing toward a crest cannot see over it, and neither can one
        # coming down toward it. The apex itself is clear. So expect one vertical stretch on each
        # side of the crest, not one stretch covering the top.
        st = blind_stretches(self.res, self.hp, self.p)
        vert = st[st["cause"].str.contains("vertical") & ((st["s_start_m"] - c).abs() < 80)]
        self.assertGreaterEqual(len(vert), 2)
        self.assertTrue((vert["s_end_m"] <= c + 5).any())     # approaching from below
        self.assertTrue((vert["s_start_m"] >= c - 5).any())   # approaching from above

    def test_long_straights_are_not_flagged(self):
        # a 100 m piece of the first straight, well away from any hairpin
        seg = self.res[(self.res["s_m"] > 20) & (self.res["s_m"] < 60)]
        self.assertLess(seg["blind"].mean(), 0.5)

    def test_stretches_table_and_causes(self):
        st = blind_stretches(self.res, self.hp, self.p)
        self.assertGreaterEqual(len(st), 8)
        self.assertTrue({"length_m", "cause", "near_hairpin"} <= set(st.columns))


class TestOsmExtraction(unittest.TestCase):
    """Fake OSM-style graph: a main road (ref NH 766E) with a side road attached."""

    @classmethod
    def setUpClass(cls):
        raw, _ = make_synthetic_ghat()
        lon, lat = raw["lon"].to_numpy(), raw["lat"].to_numpy()
        cuts = [0, 600, 1200, 1800, len(lon) - 1]
        G = nx.MultiDiGraph()
        for n, c in enumerate(cuts):
            G.add_node(n, x=lon[c], y=lat[c])
        for n in range(len(cuts) - 1):
            seg = list(zip(lon[cuts[n]:cuts[n + 1] + 1], lat[cuts[n]:cuts[n + 1] + 1]))
            geom = LineString(seg)
            G.add_edge(n, n + 1, length=float(cuts[n + 1] - cuts[n]), ref="NH 766E", geometry=geom)
            G.add_edge(n + 1, n, length=float(cuts[n + 1] - cuts[n]), ref="NH 766E",
                       geometry=LineString(seg[::-1]))
        G.add_node(99, x=lon[1200] + 0.01, y=lat[1200] + 0.01)
        G.add_edge(2, 99, length=50.0, ref="SH 9", geometry=None)
        G.add_edge(99, 2, length=50.0, ref="SH 9", geometry=None)
        cls.G, cls.lon, cls.lat = G, lon, lat

    def test_path_by_ref_returns_the_whole_main_road_in_order(self):
        lo, la = osm.path_by_ref(self.G, "NH766E")
        ends = {(round(lo[0], 6), round(la[0], 6)), (round(lo[-1], 6), round(la[-1], 6))}
        want = {(round(self.lon[0], 6), round(self.lat[0], 6)),
                (round(self.lon[-1], 6), round(self.lat[-1], 6))}
        self.assertEqual(ends, want)
        self.assertEqual(len(lo), len(self.lon))

    def test_wrong_ref_gives_clear_error(self):
        with self.assertRaises(ValueError):
            osm.path_by_ref(self.G, "NH 999")



class TestTrimToPoints(unittest.TestCase):
    def test_cuts_at_nearest_vertices_both_directions(self):
        lon, lat = np.linspace(75, 75.1, 11), np.full(11, 13.5)
        a, _ = osm.trim_to_points(lon, lat, (13.5, 75.02), (13.5, 75.07))
        self.assertEqual(len(a), 6)
        self.assertAlmostEqual(a[0], 75.02)
        b, _ = osm.trim_to_points(lon, lat, (13.5, 75.07), (13.5, 75.02))
        self.assertAlmostEqual(b[0], 75.07)

if __name__ == "__main__":
    unittest.main()
