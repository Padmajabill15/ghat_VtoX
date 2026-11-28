"""Elevation lookup from free public services (run on your laptop).

Both services use ~30-90 m terrain models, so on a hairpin road the gradient is
only approximate. The detector smooths elevation for that reason.
"""
import time

import numpy as np
import requests

OPEN_METEO = "https://api.open-meteo.com/v1/elevation"
OPEN_TOPO = "https://api.opentopodata.org/v1/srtm90m"


def _get(url, params, tries=4):
    last = None
    for t in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:120]}"
        except requests.RequestException as e:  # network trouble
            last = str(e)
        time.sleep(2 ** t)
    raise RuntimeError(f"Elevation request failed after {tries} tries: {last}")


def _open_meteo(lons, lats):
    out = []
    for i in range(0, len(lons), 100):
        la = ",".join(f"{v:.6f}" for v in lats[i:i + 100])
        lo = ",".join(f"{v:.6f}" for v in lons[i:i + 100])
        j = _get(OPEN_METEO, {"latitude": la, "longitude": lo})
        out.extend(j["elevation"])
    return np.array(out, float)


def _open_topo(lons, lats):
    out = []
    for i in range(0, len(lons), 100):
        loc = "|".join(f"{a:.6f},{b:.6f}" for a, b in zip(lats[i:i + 100], lons[i:i + 100]))
        j = _get(OPEN_TOPO, {"locations": loc})
        out.extend([r["elevation"] if r["elevation"] is not None else np.nan for r in j["results"]])
        time.sleep(1.1)  # the public server allows about 1 request per second
    return np.array(out, float)


def fetch_elevation(lons, lats):
    """Try Open-Meteo first, then OpenTopoData. Returns (elevations, source_name)."""
    errors = []
    for name, fn in (("open-meteo", _open_meteo), ("opentopodata-srtm90m", _open_topo)):
        try:
            z = fn(np.asarray(lons), np.asarray(lats))
            if len(z) == len(lons) and np.isfinite(z).any():
                return z, name
            errors.append(f"{name}: empty or wrong-length answer")
        except Exception as e:  # try the next provider
            errors.append(f"{name}: {e}")
    raise RuntimeError("; ".join(errors))
