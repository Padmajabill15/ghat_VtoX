"""Find ghat-like stretches near a point: a lot of height gain and many sharp bends. Nothing is hardcoded to a place.

    discover(lat, lon, radius_km=15) -> up to 5 Candidate(name, start, end, length_km, gain_m, hairpins)
start/end are (lat, lon): start is the low end, end the high end of the climb. Needs internet (OSM + elevation).

How: the drive network is split into chains of edges that share a road name or ref; in each chain the longest path
is taken; bends are counted on it (heading turns >= 100 degrees within 80 m); only the chains with the most bends
get an elevation lookup, sampled every ~500 m (max 30 points); the stretch is the part between the lowest and highest sample.
Ranking score = gain_m + 50 * hairpins (a plain heuristic, not validated). Candidates are leads to check on
openstreetmap.org, not confirmed ghat roads.
"""
import json
import pickle
import threading
import time
from pathlib import Path
from typing import NamedTuple

import networkx as nx
import numpy as np

from ghat.osm import _stitch, build_undirected

SAMPLE_M, MAX_SAMPLES = 500.0, 30         # elevation: about every 500 m, at most 30 points per road
BEND_WINDOW_M, BEND_DEG, MIN_BEND_SEP_M = 80.0, 100.0, 60.0
MAX_GROUPS = 60                           # roads (name/ref groups) examined, longest first
DOWNLOAD_TIMEOUT_S = 120.0                # hard limit for the road-network download
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"


class Candidate(NamedTuple):
    name: str
    start: tuple      # (lat, lon), low end
    end: tuple        # (lat, lon), high end
    length_km: float
    gain_m: float
    hairpins: int


def _key(d):
    for k in ("ref", "name"):
        v = d.get(k)
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if v:
            return str(v)
    return "(unnamed road)"


def _chains(G):
    """{label: undirected subgraph} for each connected group of edges sharing a name/ref."""
    keys = {_key(d) for _, _, d in G.edges(data=True)}
    out = {}
    for key in keys:
        H = build_undirected(G, lambda d, key=key: _key(d) == key)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        for i, comp in enumerate(comps):
            C = H.subgraph(comp).copy()
            if C.number_of_edges():
                out[key if i == 0 else f"{key} #{i + 1}"] = C
    return out


def _longest_path(C):
    n0 = next(iter(C.nodes))
    d0 = nx.single_source_dijkstra_path_length(C, n0, weight="length")
    a = max(d0, key=d0.get)
    da = nx.single_source_dijkstra_path_length(C, a, weight="length")
    b = max(da, key=da.get)
    return nx.shortest_path(C, a, b, weight="length")


def _metres(lon, lat):
    k = np.cos(np.radians(np.mean(lat)))
    return (np.asarray(lon) - lon[0]) * 111320.0 * k, (np.asarray(lat) - lat[0]) * 110540.0


def _resample(lon, lat, step):
    x, y = _metres(lon, lat)
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return t, np.interp(t, s, lon), np.interp(t, s, lat)


def count_hairpins(lon, lat, step=10.0):
    """(indices of sharp bends on the 10 m resample, the resample (s, lon, lat))."""
    s, lo, la = _resample(np.asarray(lon, float), np.asarray(lat, float), step)
    if len(s) < 4:
        return [], (s, lo, la)
    x, y = _metres(lo, la)
    th = np.unwrap(np.arctan2(np.diff(x), np.diff(y)))
    h = int(round(BEND_WINDOW_M / 2 / step))
    turn = np.array([abs(th[min(i + h, len(th) - 1)] - th[max(i - h, 0)]) for i in range(len(th))])
    sharp = np.degrees(turn) >= BEND_DEG
    peaks, last, i = [], -1e9, 0
    while i < len(sharp):
        if not sharp[i]:
            i += 1
            continue
        j = i
        while j < len(sharp) and sharp[j]:
            j += 1
        m = i + int(np.argmax(turn[i:j]))
        if s[m] - last >= MIN_BEND_SEP_M:
            peaks.append(m)
            last = s[m]
        i = j
    return peaks, (s, lo, la)


def score_chain(label, lon, lat, elevation_fn, min_gain_m, min_hairpins, min_len_km):
    """Candidate for one polyline, or None if it does not climb enough / has too few bends."""
    peaks, (s, lo, la) = count_hairpins(lon, lat)
    t = np.linspace(0.0, s[-1], int(np.clip(s[-1] // SAMPLE_M + 1, 2, MAX_SAMPLES)))
    z = np.asarray(elevation_fn(np.interp(t, s, lo), np.interp(t, s, la)), float)
    if not np.isfinite(z).any():
        return None
    z = np.where(np.isfinite(z), z, np.nanmean(z))
    i, j = int(np.argmin(z)), int(np.argmax(z))
    gain = float(z[j] - z[i])
    a, b = sorted((t[i], t[j]))
    length_km = (b - a) / 1000.0
    n = sum(1 for p in peaks if a <= s[p] <= b)
    if gain < min_gain_m or n < min_hairpins or length_km < min_len_km:
        return None
    pt = lambda tt: (float(np.interp(tt, s, la)), float(np.interp(tt, s, lo)))
    return Candidate(label, pt(t[i]), pt(t[j]), round(length_km, 2), round(gain, 0), n)


def _timed_say(progress):
    t0 = time.time()
    return lambda msg: progress(f"[{time.time() - t0:6.1f} s] {msg}")


def rank_graph(G, elevation_fn, k=5, min_gain_m=150.0, min_hairpins=3, min_len_km=1.0, probe=8, progress=print,
               max_groups=MAX_GROUPS):
    """Candidates from an OSM-style graph (nodes with x=lon, y=lat; edges with length, name/ref, geometry)."""
    say = _timed_say(progress)
    chains = _chains(G)
    total = lambda C: sum(d["length"] for _, _, d in C.edges(data=True))
    keep = sorted(chains, key=lambda n: -total(chains[n]))[:max_groups]
    say(f"checking {len(keep)} roads (of {len(chains)} groups, {G.number_of_edges()} edges)")
    chains = {n: chains[n] for n in keep}
    paths = []
    for label, C in chains.items():
        lon, lat = _stitch(C, _longest_path(C))
        if len(lon) >= 3:
            paths.append((len(count_hairpins(lon, lat)[0]), label, lon, lat))
    paths.sort(key=lambda p: -p[0])
    say(f"longest paths and bends done for {len(paths)} roads")
    out = []
    for n, label, lon, lat in paths[:probe]:          # elevation lookups only for the bendiest chains
        if n < min_hairpins:
            break
        c = score_chain(label, lon, lat, elevation_fn, min_gain_m, min_hairpins, min_len_km)
        say(f"heights for '{label}' ({n} bends): {'candidate' if c else 'rejected'}")
        if c:
            out.append(c)
    return sorted(out, key=lambda c: -(c.gain_m + 50 * c.hairpins))[:k]


def _cached_graph(lat, lon, radius_km, say):
    f = CACHE / f"discover_graph_{lat:.2f}_{lon:.2f}_{radius_km:g}.pkl"
    if f.exists():
        say("road network from cache")
        return pickle.loads(f.read_bytes())
    say("downloading the road network")
    from ghat.osm import download_graph
    # main roads only (no residential/service streets): a much smaller download, ghat roads are main roads
    box = {}

    def work():
        try:
            box["G"] = download_graph(lat, lon, radius_km * 1000.0, custom_filter=(
                '["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified"]["area"!~"yes"]'))
        except Exception as e:      # reported in the caller's thread
            box["err"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(DOWNLOAD_TIMEOUT_S)
    if th.is_alive():
        raise TimeoutError(f"The road download took longer than {DOWNLOAD_TIMEOUT_S:.0f} s, so it was stopped. "
                           "OpenStreetMap (Overpass) is slow or busy. Try a smaller radius or try again later.")
    if "err" in box:
        raise box["err"]
    G = box["G"]
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(G))
    return G


def _cached_elevation(lat, lon, radius_km, say):
    """elevation_fn that remembers every point it has looked up (json, keyed by rounded lat/lon/radius)."""
    from ghat.elevation import fetch_elevation
    f = CACHE / f"discover_elev_{lat:.2f}_{lon:.2f}_{radius_km:g}.json"
    try:
        mem = json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        mem = {}

    def fn(lons, lats):
        keys = [f"{a:.5f},{b:.5f}" for a, b in zip(lons, lats)]
        miss = [i for i, k in enumerate(keys) if k not in mem]
        if miss:
            say(f"heights: asking for {len(miss)} points")
            z = fetch_elevation(np.asarray(lons)[miss], np.asarray(lats)[miss])[0]
            for i, v in zip(miss, z):
                mem[keys[i]] = float(v) if np.isfinite(v) else None
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(mem))
        return np.array([np.nan if mem[k] is None else mem[k] for k in keys])
    return fn


def discover(lat, lon, radius_km=8.0, k=5, graph=None, elevation_fn=None, progress=print, **kw):
    """Download the drive network around (lat, lon) and return up to k candidate stretches.
    The graph and the heights are cached on disk under data/cache/, so a repeat run is instant."""
    say = _timed_say(progress)
    if graph is None:
        graph = _cached_graph(lat, lon, radius_km, say)
        say("road network ready")
    if elevation_fn is None:
        elevation_fn = _cached_elevation(lat, lon, radius_km, say)
    return rank_graph(graph, elevation_fn, k=k, progress=progress, **kw)
