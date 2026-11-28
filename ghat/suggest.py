"""Suggest ghat road stretches near a place, from OpenStreetMap (Overpass). Needs internet.
Ways whose name contains 'ghat' are grouped by name; each group gives a start and an end (its two farthest-apart points).
The result is a suggestion: check the stretch on openstreetmap.org before downloading it.
"""
import math
import re
import time

import requests

OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
HEADERS = {"User-Agent": "ghat-v2x-student-project/1.0"}
MAJOR = "motorway|trunk|primary|secondary|tertiary|unclassified|residential"


def hav_m(a, b):
    """Distance in metres between two (lat, lon) points."""
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def parse_center(text, geocode=None):
    """'lat, lon' -> (lat, lon); otherwise a place name through `geocode` (default: OpenStreetMap geocoder)."""
    t = (text or "").strip()
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*", t)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Latitude must be -90 to 90 and longitude -180 to 180.")
        return lat, lon
    if not t:
        raise ValueError("Type a place name or lat,lon, or press 'Use my location'.")
    if geocode is None:
        from ghat.osm import geocode as geocode
    return tuple(geocode(t))


def query_text(lat, lon, radius_m):
    return (f'[out:json][timeout:60];way(around:{int(radius_m)},{lat},{lon})["highway"~"^({MAJOR})$"]'
            f'["name"~"ghat|ghats|ghaat|ghāt",i];out geom;')


def group_ghats(elements, here):
    """Overpass 'out geom' elements -> list of dicts sorted by distance from `here` (lat, lon)."""
    groups = {}
    for el in elements:
        name = (el.get("tags") or {}).get("name")
        pts = [(g["lat"], g["lon"]) for g in el.get("geometry") or []]
        if name and pts:
            groups.setdefault(name.strip(), []).extend(pts)
    out = []
    for name, pts in groups.items():
        pts = pts[:: max(1, len(pts) // 300)] + [pts[0], pts[-1]]      # keep it small for the pair search
        best = max(((hav_m(a, b), a, b) for i, a in enumerate(pts) for b in pts[i + 1:]), default=None)
        if not best or best[0] < 800:                                # shorter than 0.8 km is not a ghat stretch
            continue
        out.append({"name": name, "start": best[1], "end": best[2], "span_km": round(best[0] / 1000, 1),
                    "from_you_km": round(min(hav_m(here, p) for p in pts) / 1000, 1)})
    return sorted(out, key=lambda d: d["from_you_km"])


def nearby_ghats(lat, lon, radius_km=25, fetch=None):
    """Ghat-named road stretches within radius_km of (lat, lon). Raises RuntimeError if Overpass is unreachable."""
    q = query_text(lat, lon, radius_km * 1000)
    if fetch is None:
        def fetch(query):
            last = None
            for url in OVERPASS * 2:
                try:
                    r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=90)
                    if r.status_code == 200:
                        return r.json()
                    last = f"HTTP {r.status_code}"
                except Exception as e:  # network or busy server
                    last = str(e)[:100]
                time.sleep(2)
            raise RuntimeError(f"The OpenStreetMap server is not answering ({last}). Try again in a minute.")
    return group_ghats(fetch(q).get("elements", []), (lat, lon))
