"""Candidate scoring on a synthetic graph (no internet). Run:  python -m unittest tests.test_discover -v"""
import sys
import unittest
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.discover import discover  # noqa: E402

LAT0, LON0 = 13.0, 75.0
LON_W, LON_E = LON0, LON0 + 0.0030        # ~330 m wide switchbacks


def add_road(G, pts, name, first_id):
    ids = list(range(first_id, first_id + len(pts)))
    for i, (la, lo) in zip(ids, pts):
        G.add_node(i, x=lo, y=la)
    for a, b in zip(ids[:-1], ids[1:]):
        pa, pb = G.nodes[a], G.nodes[b]
        d = (((pa["x"] - pb["x"]) * 108000) ** 2 + ((pa["y"] - pb["y"]) * 110540) ** 2) ** 0.5
        G.add_edge(a, b, 0, name=name, length=d, geometry=None)
        G.add_edge(b, a, 0, name=name, length=d, geometry=None)


def graph():
    G = nx.MultiDiGraph()
    zig = []
    for k in range(8):                                   # switchbacks climbing north
        la = LAT0 + k * 0.0007
        zig += [(la, LON_W), (la, LON_E)] if k % 2 == 0 else [(la, LON_E), (la, LON_W)]
    add_road(G, zig, "Zig Ghat Road", 0)
    add_road(G, [(LAT0 + 0.05 + i * 0.002, LON0 + 0.1) for i in range(10)], "Straight Climb", 100)   # steep, no bends
    add_road(G, [(LAT0 + 0.2, LON0 + 0.2 + i * 0.001) for i in range(10)], "Flat Road", 200)        # flat
    return G


def elevation(lons, lats):
    return (lats - LAT0) * 110540.0 * 0.8                 # 80 % grade everywhere: gain depends on north-south extent


class TestDiscover(unittest.TestCase):
    def test_ranks_switchback_road_first_and_drops_others(self):
        out = discover(LAT0, LON0, graph=graph(), elevation_fn=elevation, min_len_km=0.5)
        self.assertEqual([c.name for c in out], ["Zig Ghat Road"])     # straight: no bends; flat: no gain
        c = out[0]
        self.assertGreaterEqual(c.hairpins, 5)
        self.assertGreater(c.gain_m, 300)
        self.assertLess(c.start[0], c.end[0])                          # start is the low end
        self.assertGreater(c.length_km, 1.0)

    def test_thresholds_and_limit(self):
        self.assertEqual(discover(LAT0, LON0, graph=graph(), elevation_fn=elevation, min_gain_m=1e5), [])
        out = discover(LAT0, LON0, graph=graph(), elevation_fn=elevation, min_hairpins=0, min_len_km=0.1, k=1)
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
