"""Get one road's centreline from OpenStreetMap.

Run this on YOUR laptop (it needs internet). Two ways to pick the road:
  * by road reference, e.g. ref="NH 766E"  (longest connected piece of that road
    inside the search circle), or
  * by two clicks: start and end coordinates (shortest path between them).
"""
import time
import re

import networkx as nx
import numpy as np


def _norm_ref(r):
    return re.sub(r"[\s\-]", "", str(r)).upper()


def _ref_matches(ref_value, wanted):
    if ref_value is None:
        return False
    vals = ref_value if isinstance(ref_value, (list, tuple)) else str(ref_value).split(";")
    return any(_norm_ref(v) == _norm_ref(wanted) for v in vals)


def build_undirected(G, predicate=None):
    """Collapse a directed OSM graph into a simple undirected graph (shortest parallel edge)."""
    H = nx.Graph()
    for u, v, _k, d in G.edges(keys=True, data=True):
        if predicate is not None and not predicate(d):
            continue
        length = float(d.get("length", 0.0))
        if H.has_edge(u, v) and H[u][v]["length"] <= length:
            continue
        H.add_edge(u, v, length=length, geometry=d.get("geometry"), u=u)
    for n in H.nodes:
        H.nodes[n]["x"], H.nodes[n]["y"] = G.nodes[n]["x"], G.nodes[n]["y"]
    return H


def _stitch(H, path):
    """Walk a node path and join the edge geometries into one lon/lat polyline."""
    pts = []
    for a, b in zip(path[:-1], path[1:]):
        e = H[a][b]
        if e.get("geometry") is not None:
            coords = list(e["geometry"].coords)
        else:
            coords = [(H.nodes[e["u"]]["x"], H.nodes[e["u"]]["y"]),
                      (H.nodes[b if e["u"] == a else a]["x"],
                       H.nodes[b if e["u"] == a else a]["y"])]
        if e["u"] != a:
            coords = coords[::-1]
        pts.extend(coords if not pts else coords[1:])
    arr = np.array(pts, float)
    keep = np.r_[True, np.any(np.diff(arr, axis=0) != 0, axis=1)]
    arr = arr[keep]
    return arr[:, 0], arr[:, 1]  # lon, lat


def path_by_ref(G, ref):
    H = build_undirected(G, lambda d: _ref_matches(d.get("ref"), ref))
    if H.number_of_edges() == 0:
        raise ValueError(f"No road with ref '{ref}' found inside the search circle. "
                         "Check the tag on openstreetmap.org, or use --start/--end instead.")
    comp = max(nx.connected_components(H), key=lambda c: sum(
        H[a][b]["length"] for a, b in H.subgraph(c).edges))
    C = H.subgraph(comp).copy()
    n0 = next(iter(C.nodes))
    d0 = nx.single_source_dijkstra_path_length(C, n0, weight="length")
    a = max(d0, key=d0.get)
    da = nx.single_source_dijkstra_path_length(C, a, weight="length")
    b = max(da, key=da.get)
    path = nx.shortest_path(C, a, b, weight="length")
    return _stitch(C, path)


def path_by_points(G, start, end):
    import osmnx as ox
    H = build_undirected(G)
    a = ox.distance.nearest_nodes(G, X=start[1], Y=start[0])
    b = ox.distance.nearest_nodes(G, X=end[1], Y=end[0])
    path = nx.shortest_path(H, a, b, weight="length")
    lon, lat = _stitch(H, path)
    return trim_to_points(np.asarray(lon), np.asarray(lat), start, end)


def trim_to_points(lon, lat, start, end):
    """Cut the line at the vertices nearest to start and end (lat, lon). The graph is simplified, so
    its nodes are only at junctions and a start/end point mid-road would otherwise snap to a far junction."""
    k = np.cos(np.radians(np.mean(lat)))
    near = lambda p: int(np.argmin(((lon - p[1]) * k) ** 2 + (lat - p[0]) ** 2))
    i, j = near(start), near(end)
    sl = slice(i, j + 1) if i <= j else slice(i, j - 1 if j > 0 else None, -1)
    return lon[sl], lat[sl]


def download_graph(lat, lon, dist_m, cache_dir=None, custom_filter=None):
    import osmnx as ox
    if cache_dir:
        ox.settings.cache_folder = str(cache_dir)
    ox.settings.use_cache = True
    # the main Overpass server is sometimes busy or unreachable: try a mirror, short timeout, a few attempts
    ox.settings.requests_timeout = 90
    last = None
    for attempt in range(2):
        for base in ("https://overpass-api.de/api", "https://overpass.kumi.systems/api"):
            try:
                ox.settings.overpass_url = base
                kw = {"custom_filter": custom_filter} if custom_filter else {"network_type": "drive"}
                return ox.graph_from_point((lat, lon), dist=dist_m, simplify=True, retain_all=True, **kw)
            except Exception as e:  # timeout, busy server, bad answer
                last = e
        time.sleep(5)
    raise RuntimeError("OpenStreetMap servers did not answer (tried two servers twice). "
                       "Try again in a few minutes. Last error: " + str(last)[:150])


def geocode(place):
    import re
    import osmnx as ox
    # try the text as typed, then without the words ghat/ghats/road/pass, then just the first part before a comma
    base = " ".join(place.split())
    tries = [base, re.sub(r"\b(ghats?|road|pass)\b", "", base, flags=re.I)]
    tries.append(tries[-1].split(",")[0])
    tries = [" ".join(re.sub(r"\s+,", ",", t).replace(" ,", ",").split()).strip(" ,") for t in tries]
    last = None
    for t in dict.fromkeys(x for x in tries if x):
        try:
            return ox.geocode(t)  # (lat, lon)
        except Exception as e:  # not found, or no network
            last = e
    raise RuntimeError(f"Nominatim found nothing for '{place}' (also tried shorter forms). "
                       "Try a village or town name nearby, or use 'Two points'. " + str(last)[:120])
