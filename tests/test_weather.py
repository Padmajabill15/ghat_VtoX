import unittest

from ghat.weather import fetch_weather, weather_to_params


class Resp:
    def __init__(self, j, ok=True):
        self.j, self.ok = j, ok

    def raise_for_status(self):
        if not self.ok:
            raise ValueError("500")

    def json(self):
        return self.j


class TestWeather(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(weather_to_params({"precip_mm": 0.0, "visibility_m": 20000})[:2], (0.38, None))
        self.assertEqual(weather_to_params({"precip_mm": 1.0, "visibility_m": 5000})[:2], (0.30, None))
        self.assertEqual(weather_to_params({"precip_mm": 4.0, "visibility_m": 120})[:2], (0.25, 120.0))
        self.assertEqual(weather_to_params(None)[:2], (0.38, None))

    def test_fetch_parses_and_fails_politely(self):
        ok = Resp({"current": {"precipitation": 1.2, "time": "t"}, "hourly": {"visibility": [800.0]}})
        w = fetch_weather(13.5, 75.1, get=lambda *a, **k: ok)
        self.assertEqual((w["precip_mm"], w["visibility_m"]), (1.2, 800.0))
        with self.assertRaises(RuntimeError):
            fetch_weather(13.5, 75.1, get=lambda *a, **k: Resp({}, ok=False))
        w2 = fetch_weather(1, 1, get=lambda *a, **k: Resp({"current": {}, "hourly": {}}))
        self.assertEqual((w2["precip_mm"], w2["visibility_m"]), (0.0, None))


if __name__ == "__main__":
    unittest.main()
