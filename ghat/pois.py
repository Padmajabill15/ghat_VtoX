"""Fuel stations and tourist places near a road, from OpenStreetMap (Overpass API). Optional add-on.

    python scripts/fetch_pois.py --road-dir outputs/agumbe_v30 --radius 5000     (needs internet, once)

Saves <road dir>/pois.csv: name, kind, category (fuel / tourist), lat, lon, s_m (nearest point along the road),
dist_road_m (straight-line distance from the road). Place data (c) OpenStreetMap contributors (ODbL); coverage of
small places varies, so a missing place means "not mapped", not "not there".
"""
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OVERPASS = "https://overpass-api.de/api/interpreter"
TOURIST = {"tourism": ["viewpoint", "attraction", "museum", "picnic_site", "camp_site", "zoo", "theme_park"],
           "natural": ["waterfall", "peak", "cave_entrance"], "waterway": ["waterfall"],
           "historic": ["monument", "memorial", "fort", "ruins", "castle", "archaeological_site"]}
COLS = ["name", "kind", "category", "lat", "lon", "s_m", "dist_road_m"]


def query(bbox):
    s, w, n, e = bbox
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    parts = [f'nwr["amenity"="fuel"]{b};']
    for k, vals in TOURIST.items():
        parts.append(f'nwr["{k}"~"^({"|".join(vals)})$"]{b};')
    parts.append(f'nwr["amenity"="place_of_worship"]["name"]["tourism"]{b};')
    return "[out:json][timeout:60];(" + "".join(parts) + ");out center tags;"


def _kind(tags):
    if tags.get("amenity") == "fuel":
        return "fuel station", "fuel"
    for k in ("natural", "waterway", "tourism", "historic"):
        if k in tags and tags[k] in TOURIST.get(k, []):
            return tags[k].replace("_", " "), "tourist"
    if tags.get("amenity") == "place_of_worship":
        return "temple / place of worship", "tourist"
    return None, None


def haversine_m(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(a))


def parse(data, road_df, radius_m=5000.0):
    """Overpass JSON -> DataFrame (COLS), each place tied to its nearest road point. Places farther than radius_m dropped."""
    lat_r, lon_r, s_r = road_df["lat"].to_numpy(float), road_df["lon"].to_numpy(float), road_df["s_m"].to_numpy(float)
    rows, seen = [], set()
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        kind, cat = _kind(tags)
        if kind is None:
            continue
        lat, lon = el.get("lat", el.get("center", {}).get("lat")), el.get("lon", el.get("center", {}).get("lon"))
        if lat is None or lon is None:
            continue
        d = haversine_m(lat_r, lon_r, float(lat), float(lon))
        i = int(np.argmin(d))
        if d[i] > radius_m:
            continue
        name = tags.get("name:en") or tags.get("name") or (tags.get("brand") and f"{tags['brand']} fuel station") or f"(unnamed {kind})"
        key = (name, round(float(lat), 3), round(float(lon), 3))
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(name=name, kind=kind, category=cat, lat=float(lat), lon=float(lon),
                         s_m=round(float(s_r[i]), 1), dist_road_m=round(float(d[i]), 0)))
    out = pd.DataFrame(rows, columns=COLS)
    return out.sort_values(["category", "s_m"]).reset_index(drop=True)


def fetch(road_df, radius_m=5000.0, url=OVERPASS, timeout=90):
    lat, lon = road_df["lat"].to_numpy(float), road_df["lon"].to_numpy(float)
    dlat = radius_m / 111_000
    dlon = radius_m / (111_000 * max(0.2, math.cos(math.radians(float(np.mean(lat))))))
    bbox = (lat.min() - dlat, lon.min() - dlon, lat.max() + dlat, lon.max() + dlon)
    body = urllib.parse.urlencode({"data": query(bbox)}).encode()
    req = urllib.request.Request(url, body, {"User-Agent": "ghat-v2x-simulator (student project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return parse(data, road_df, radius_m)


def load(road_dir):
    f = Path(road_dir) / "pois.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=COLS)


def save(pois, road_dir):
    pois.to_csv(Path(road_dir) / "pois.csv", index=False)
