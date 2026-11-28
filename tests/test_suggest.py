import unittest

from ghat.suggest import group_ghats, hav_m, nearby_ghats, parse_center, query_text


def way(name, pts):
    return {"type": "way", "tags": {"name": name, "highway": "primary"},
            "geometry": [{"lat": a, "lon": b} for a, b in pts]}


class SuggestTests(unittest.TestCase):
    def test_distance(self):
        self.assertAlmostEqual(hav_m((0, 0), (0, 1)) / 1000, 111.19, delta=0.5)

    def test_parse_center(self):
        self.assertEqual(parse_center("13.5, 75.1"), (13.5, 75.1))
        self.assertEqual(parse_center("13.5 75.1"), (13.5, 75.1))
        self.assertEqual(parse_center("Agumbe", geocode=lambda t: (1.0, 2.0)), (1.0, 2.0))
        with self.assertRaises(ValueError):
            parse_center("")
        with self.assertRaises(ValueError):
            parse_center("95, 10")

    def test_group_and_filter(self):
        els = [way("Agumbe Ghat Road", [(13.49, 75.06), (13.495, 75.08)]),
               way("Agumbe Ghat Road", [(13.495, 75.08), (13.50, 75.09)]),
               way("Tiny Ghat", [(13.0, 75.0), (13.001, 75.0)])]            # about 110 m: dropped
        out = group_ghats(els, (13.4, 75.0))
        self.assertEqual([g["name"] for g in out], ["Agumbe Ghat Road"])
        g = out[0]
        self.assertEqual({g["start"], g["end"]}, {(13.49, 75.06), (13.50, 75.09)})
        self.assertGreater(g["span_km"], 3)

    def test_sorted_by_distance_and_query(self):
        els = [way("Far Ghat", [(14.0, 75.0), (14.02, 75.0)]), way("Near Ghat", [(13.1, 75.0), (13.12, 75.0)])]
        out = nearby_ghats(13.0, 75.0, 25, fetch=lambda q: {"elements": els})
        self.assertEqual([g["name"] for g in out], ["Near Ghat", "Far Ghat"])
        self.assertIn("around:25000,13.0,75.0", query_text(13.0, 75.0, 25000))


if __name__ == "__main__":
    unittest.main()
