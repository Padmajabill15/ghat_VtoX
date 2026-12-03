"""Road surface + weather -> grip and safe speed, with checked step-by-step reasoning (chain of thought).

ASSUMPTIONS (not measured): dry grip and speed caps per surface below; rain/fog lower the grip in proportion to
the weather grip (weather.py: dry 0.38, rain 0.30, heavy rain 0.25). Surface stretches come from OpenStreetMap
'surface' tags (scripts/fetch_surface.py, needs internet once) or are typed in by the user.
With no surface stretches every number here equals the old constant-grip simulator.
"""
import math
import re

import numpy as np
import pandas as pd

G = 9.81
DRY = 0.38                    # dry asphalt grip used by the simulator (SimParams.friction default)
# kind -> (dry grip, speed cap km/h or None, plain words)
SURFACE = {
    "asphalt": (0.38, None, "asphalt"),
    "concrete": (0.38, None, "concrete"),
    "paved": (0.38, None, "paved road"),
    "potholes": (0.38, 15.0, "asphalt with potholes"),
    "compacted": (0.33, 25.0, "compacted earth"),
    "gravel": (0.30, 20.0, "gravel"),
    "unpaved": (0.28, 20.0, "unpaved road"),
    "dirt": (0.28, 20.0, "dirt road"),
    "mud": (0.20, 10.0, "mud"),
}
# OpenStreetMap surface tag -> our kind
OSM_MAP = {"asphalt": "asphalt", "chipseal": "asphalt", "paved": "paved", "concrete": "concrete",
           "concrete:plates": "concrete", "paving_stones": "paved", "sett": "paved", "compacted": "compacted",
           "fine_gravel": "gravel", "gravel": "gravel", "pebblestone": "gravel", "unpaved": "unpaved",
           "ground": "dirt", "dirt": "dirt", "earth": "dirt", "sand": "dirt", "mud": "mud", "grass": "dirt"}


def parse_stretches(text):
    """'gravel 2000-2600, mud 4100-4300' -> ((2000, 2600, 'gravel'), ...). Unknown kinds raise ValueError."""
    out = []
    for part in re.split(r"[;,\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"([a-z_]+)\s+(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)", part.lower())
        if not m or m.group(1) not in SURFACE:
            raise ValueError(f"cannot read '{part}': use e.g. 'gravel 2000-2600' with one of {', '.join(SURFACE)}")
        a, b = sorted((float(m.group(2)), float(m.group(3))))
        out.append((a, b, m.group(1)))
    return tuple(out)


def load_surface(road_dir):
    """<road dir>/surface.csv (s_start_m, s_end_m, surface) -> stretches tuple; () if missing."""
    from pathlib import Path
    f = Path(road_dir) / "surface.csv"
    if not f.exists():
        return ()
    df = pd.read_csv(f)
    return tuple((float(r.s_start_m), float(r.s_end_m), str(r.surface)) for r in df.itertuples()
                 if str(r.surface) in SURFACE and str(r.surface) not in ("asphalt", "concrete", "paved"))


def kind_array(s, stretches):
    """Surface kind per segment start s (default asphalt); later stretches win where they overlap."""
    k = np.full(len(s), "asphalt", dtype=object)
    for a, b, kind in stretches:
        k[(s >= a) & (s < b)] = kind
    return k


def grip_array(s, stretches, friction):
    """Grip per segment = surface dry grip scaled by the weather (friction / 0.38). No stretches -> exactly friction."""
    g = np.full(len(s), float(friction))
    for a, b, kind in stretches:
        g[(s >= a) & (s < b)] = SURFACE[kind][0] * friction / DRY
    return g


def cap_array(s, stretches):
    """Speed cap (m/s) per segment from the surface; inf where none."""
    c = np.full(len(s), np.inf)
    for a, b, kind in stretches:
        cap = SURFACE[kind][1]
        if cap is not None:
            c[(s >= a) & (s < b)] = cap / 3.6
    return c


def stop_dist(v_mps, grip, reaction_s):
    return v_mps * reaction_s + v_mps ** 2 / (2 * grip * G)


def safe_speed(sight_m, grip, reaction_s):
    """Highest speed (m/s) whose stopping distance (reaction + braking) fits in sight_m."""
    b = grip * G
    return b * (-reaction_s + math.sqrt(reaction_s ** 2 + 2 * max(sight_m, 0.0) / b))


def weather_word(friction, vis_cap_m):
    w = "heavy rain" if friction <= 0.25 + 1e-9 else "rain" if friction < DRY - 1e-9 else "dry"
    return w + (f" with fog (sight at most {vis_cap_m:.0f} m)" if vis_cap_m else "")


def speed_chain(sim, a, b, d):
    """Checked reasoning for one stretch [a, b) driven in direction d: weather, surface, grip, sight, safe speed.
    Returns (steps, facts). facts holds every number the steps may use."""
    r, p = sim.road, sim.p
    i = (r.s >= a) & (r.s < b)
    if not i.any():
        i = r.idx(a)
        i = np.arange(len(r.s)) == i
    vis = (r.vis_fwd if d == 1 else r.vis_bwd)[i]
    sight = float(vis.min()) if p.vis_cap_m is None else float(min(vis.min(), p.vis_cap_m))
    grip = float(sim.mu[i].min())
    kinds = [k for k in dict.fromkeys(kind_array(r.s[i], p.surface))]
    worst = min(kinds, key=lambda k: SURFACE[k][0])
    vlim = p.speed_kmh
    cap = SURFACE[worst][1]
    stop = stop_dist(vlim / 3.6, grip, p.reaction_s)
    vs = safe_speed(sight, grip, p.reaction_s) * 3.6
    advise = math.floor(min(vs, cap if cap else vlim, vlim))
    facts = dict(a=a, b=b, sight=sight, grip=grip, stop=stop, vs=vs, advise=advise, vlim=vlim, cap=cap,
                 friction=p.friction, kind=worst)
    steps = [f"Weather: {weather_word(p.friction, p.vis_cap_m)}, grip {p.friction:.2f}.",
             f"Surface at km {a / 1000:.2f}-{b / 1000:.2f}: {SURFACE[worst][2]}, grip {grip:.2f}"
             + (f", speed at most {cap:.0f} km/h." if cap else ".")]
    steps.append(f"At {vlim:.0f} km/h a driver needs {stop:.0f} m to stop (reaction {p.reaction_s:.1f} s + braking).")
    if stop > sight:
        steps.append(f"The driver can see only {sight:.0f} m here. {stop:.0f} m is more than {sight:.0f} m, "
                     f"so {vlim:.0f} km/h is too fast.")
    else:
        steps.append(f"The driver can see {sight:.0f} m here. {stop:.0f} m is within {sight:.0f} m.")
    steps.append(f"Safe speed here: {advise:.0f} km/h.")
    return steps, facts


def check_speed_chain(steps, facts, sim):
    """(ok, problems): numbers come from the facts, comparisons are true, the advice is recomputed."""
    p = sim.p
    probs = []
    allowed = {f"{x:.0f}" for x in (facts["sight"], facts["stop"], facts["advise"], facts["vlim"])}
    allowed |= {f"{facts['grip']:.2f}", f"{facts['friction']:.2f}", f"{p.reaction_s:.1f}",
                f"{facts['a'] / 1000:.2f}", f"{facts['b'] / 1000:.2f}"}
    if facts["cap"]:
        allowed.add(f"{facts['cap']:.0f}")
    if p.vis_cap_m:
        allowed.add(f"{p.vis_cap_m:.0f}")
    for s in steps:
        for n in re.findall(r"\d+(?:\.\d+)?", s):
            if n not in allowed:
                probs.append(f"number {n} not in the facts")
        for x, word, y in re.findall(r"(\d+) m is (more than|within) (\d+) m", s):
            if (word == "more than") != (float(x) > float(y)):
                probs.append(f"'{x} m is {word} {y} m' is false")
    sight = facts["sight"]
    vs = safe_speed(sight, facts["grip"], p.reaction_s) * 3.6
    if abs(stop_dist(vs / 3.6, facts["grip"], p.reaction_s) - sight) > 0.5:
        probs.append("safe speed does not stop within the sight distance")
    want = math.floor(min(vs, facts["cap"] or facts["vlim"], facts["vlim"]))
    if int(facts["advise"]) != want or not steps[-1].startswith(f"Safe speed here: {want:.0f} km/h"):
        probs.append("advised speed is not the lowest limit")
    return not probs, probs


def stretches_to_check(sim, blind=None, max_n=12):
    """Stretches worth advising on: the blind stretches (blindspots.csv) plus every surface stretch."""
    out = []
    if blind is not None and len(blind):
        out += [(float(r.s_start_m), float(r.s_end_m)) for r in blind.itertuples()]
    out += [(a, b) for a, b, _ in sim.p.surface]
    out = sorted(set(out))
    return out[:max_n] if max_n else out


def conditions_table(sim, blind=None, d=None, max_n=12):
    """One row per stretch: safe speed in each direction with its checked chain."""
    rows = []
    for a, b in stretches_to_check(sim, blind, max_n):
        for dd in ((d,) if d else (sim.up_dir, -sim.up_dir)):
            st, f = speed_chain(sim, a, b, dd)
            ok, _ = check_speed_chain(st, f, sim)
            rows.append(dict(km=f"{a / 1000:.2f}-{b / 1000:.2f}", direction="uphill" if dd == sim.up_dir else "downhill",
                             surface=SURFACE[f["kind"]][2], grip=round(f["grip"], 2), sight_m=round(f["sight"]),
                             stop_m_at_limit=round(f["stop"]), safe_kmh=int(f["advise"]), checked=ok, steps=st))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- OpenStreetMap surface tags (needs internet once)
OVERPASS = "https://overpass-api.de/api/interpreter"
BAD_SMOOTHNESS = {"bad", "very_bad", "horrible", "very_horrible", "impassable"}


def surface_query(bbox):
    s, w, n, e = bbox
    return (f"[out:json][timeout:60];way[\"highway\"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});out tags geom;")


def parse_surface(data, road_df, max_dist_m=25.0, min_len_m=20.0):
    """Overpass answer -> DataFrame(s_start_m, s_end_m, surface, osm_surface, source). Each 5 m road segment takes the
    surface of the nearest mapped way within max_dist_m; untagged -> asphalt (ASSUMED). 'smoothness' bad -> potholes."""
    lat, lon = road_df["lat"].to_numpy(float), road_df["lon"].to_numpy(float)
    s = road_df["s_m"].to_numpy(float)
    k = 111_000 * math.cos(math.radians(float(np.mean(lat))))
    px, py = lon * k, lat * 111_000
    best_d = np.full(len(s), np.inf)
    kind = np.full(len(s), "asphalt", dtype=object)
    tag = np.full(len(s), "", dtype=object)
    for el in data.get("elements", []):
        g = el.get("geometry") or []
        if len(g) < 2:
            continue
        t = el.get("tags", {})
        osm = t.get("surface", "")
        kd = OSM_MAP.get(osm, "asphalt")
        if t.get("smoothness") in BAD_SMOOTHNESS and kd in ("asphalt", "paved", "concrete"):
            kd, osm = "potholes", (osm or "?") + f" (smoothness={t['smoothness']})"
        gx = np.array([q["lon"] for q in g]) * k
        gy = np.array([q["lat"] for q in g]) * 111_000
        for i in range(len(g) - 1):                       # distance from every road point to this way segment
            ax, ay, bx, by = gx[i], gy[i], gx[i + 1], gy[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy or 1e-9
            u = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1)
            d = np.hypot(px - (ax + u * dx), py - (ay + u * dy))
            m = (d < best_d) & (d <= max_dist_m)
            best_d[m], kind[m], tag[m] = d[m], kd, osm
    rows, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and kind[j + 1] == kind[i]:
            j += 1
        end = s[j + 1] if j + 1 < len(s) else s[j] + 5.0
        if kind[i] != "asphalt" and end - s[i] >= min_len_m:
            rows.append(dict(s_start_m=float(s[i]), s_end_m=float(end), surface=kind[i], osm_surface=tag[i],
                             source="OpenStreetMap"))
        i = j + 1
    return pd.DataFrame(rows, columns=["s_start_m", "s_end_m", "surface", "osm_surface", "source"])


def fetch_surface(road_df, url=OVERPASS, timeout=90):
    import json
    import urllib.parse
    import urllib.request
    lat, lon = road_df["lat"].to_numpy(float), road_df["lon"].to_numpy(float)
    pad = 0.002
    bbox = (lat.min() - pad, lon.min() - pad, lat.max() + pad, lon.max() + pad)
    body = urllib.parse.urlencode({"data": surface_query(bbox)}).encode()
    req = urllib.request.Request(url, body, {"User-Agent": "ghat-v2x-simulator (student project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return parse_surface(data, road_df)
