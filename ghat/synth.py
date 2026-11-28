"""Synthetic ghat road with KNOWN ground truth (used for testing and offline demos).

Not real data. It stacks hairpins that alternate left/right, adds gentle bends,
a 6 % climb and one crest, then places the road near Karnataka's Western Ghats
only so that the coordinates look familiar.
"""
import numpy as np
import pandas as pd

from .geometry import to_xy, to_lonlat

ORIGIN_LON, ORIGIN_LAT = 74.55, 14.50  # arbitrary spot, NOT a real road


def make_synthetic_ghat(seed=7, n_hairpins=8, crest=True):
    rng = np.random.default_rng(seed)
    elems = []  # (kind, length_m, curvature_1pm)
    for h in range(n_hairpins):
        sg = 1 if h % 2 == 0 else -1          # hairpins alternate left / right
        elems.append(("straight", rng.uniform(110, 230), 0.0))
        if rng.random() < 0.7:
            # S-bend: a gentle bend and its mirror image. The first bend is on the same side as
            # the next hairpin, so every leg drifts away from the legs already built (no crossings).
            ang = np.radians(rng.uniform(15, 30))
            R = rng.uniform(90, 140)
            elems.append(("bend", ang * R, sg / R))
            elems.append(("straight", rng.uniform(20, 40), 0.0))
            elems.append(("bend", ang * R, -sg / R))
        R = rng.uniform(14, 22)
        elems.append(("hairpin", np.pi * R, sg / R))
    elems.append(("straight", 150.0, 0.0))

    xs, ys, theta = [0.0], [0.0], 0.0
    truth, straights, s_now = [], [], 0.0
    for kind, length, kappa in elems:
        n = int(round(length))
        if kind == "hairpin":
            truth.append((s_now, s_now + n))
        if kind == "straight":
            straights.append((n, s_now))
        for _ in range(n):
            theta += kappa * 1.0
            xs.append(xs[-1] + np.cos(theta))
            ys.append(ys[-1] + np.sin(theta))
        s_now += n
    xs, ys = np.array(xs), np.array(ys)
    s = np.arange(len(xs), dtype=float)

    z = 100.0 + 0.06 * s  # 6 % climb
    crest_s = None
    if crest:
        n_long, s_long = max(straights)          # longest straight: crest in its middle
        crest_s = s_long + n_long / 2.0
        z = z + 3.0 * np.exp(-((s - crest_s) / 30.0) ** 2)

    x0, y0, epsg = to_xy(np.array([ORIGIN_LON]), np.array([ORIGIN_LAT]))
    lon, lat = to_lonlat(x0[0] + xs, y0[0] + ys, epsg)
    df = pd.DataFrame({"s_m": s, "lon": lon, "lat": lat, "elev_m": z})
    meta = {
        "name": "synthetic_ghat", "synthetic": True, "seed": seed,
        "hairpin_truth_s": truth, "crest_s": crest_s,
        "note": "Synthetic road for testing. Not a real location.",
    }
    return df, meta
