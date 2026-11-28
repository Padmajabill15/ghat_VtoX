"""Choose ASSUMED pull-out (passing place) locations. Real pull-out locations are unknown.

Run:  python -m ghat.pullouts --speed 30
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ghat.sim_road import load_road, road_dir_for_speed


def candidate_runs(road, min_radius_m=150.0, min_len_m=15.0):
    """Contiguous stretches with low curvature and visible > required both ways, at least min_len_m long."""
    ok = (road.curvature < 1.0 / min_radius_m) & (np.minimum(road.vis_fwd, road.vis_bwd) > road.required)
    runs, start = [], None
    for i, good in enumerate(np.append(ok, False)):
        if good and start is None:
            start = i
        elif not good and start is not None:
            s0, s1 = road.s[start], road.s[i - 1] + 5.0   # each row covers 5 m
            if s1 - s0 >= min_len_m:
                runs.append((s0, s1))
            start = None
    return runs


def choose_pullouts(road, min_radius_m=150.0, min_len_m=15.0, min_spacing_m=300.0, max_len_m=30.0):
    """Greedy along s: place a min_len_m pull-out at the first clear spot >= min_spacing_m after the last one.
    A long clear run can hold several pull-outs. Length = clear run left, capped at max_len_m."""
    chosen, last = [], -np.inf
    for s0, s1 in candidate_runs(road, min_radius_m, min_len_m):
        start = max(s0, last + min_spacing_m)
        while start + min_len_m <= s1:
            chosen.append((start, min(start + max_len_m, s1)))
            last = start
            start += min_spacing_m
    df = pd.DataFrame(chosen, columns=["s_start_m", "s_end_m"])
    df["s_mid_m"] = (df.s_start_m + df.s_end_m) / 2
    df["length_m"] = df.s_end_m - df.s_start_m
    i = road.idx(df.s_mid_m.to_numpy())
    df["x"] = road.df.x.to_numpy()[i] if "x" in road.df else np.nan
    df["y"] = road.df.y.to_numpy()[i] if "y" in road.df else np.nan
    df["assumed"] = True
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def irc_pullouts(road, pullouts, hairpins=None, per_km=2.0, length_m=30.0):
    """'What if the road met IRC:52' (ASSUMED reading): a passing place at every hairpin (a hairpin built to IRC
    is widened, so two vehicles can pass there) and extra passing places so there are at least per_km per km.
    Added rows get irc_added=True. Sight distance is NOT changed: hairpins stay as blind as before."""
    po = pullouts.copy()
    po["irc_added"] = False
    rows = [] if po.empty else [(float(a), float(b)) for a, b in zip(po.s_start_m, po.s_end_m)]
    added = []

    def free(a, b):
        return all(b + 20 < x or a - 20 > y for x, y in rows + added)

    for h in (hairpins.itertuples() if hairpins is not None and len(hairpins) else []):
        mid = (float(h.s_start_m) + float(h.s_end_m)) / 2
        a, b = max(0.0, mid - length_m / 2), min(road.length, mid + length_m / 2)
        if free(a, b):
            added.append((a, b))
    gap = 1000.0 / per_km
    while True:                                          # split the longest gap until every gap <= 1000/per_km
        pts = sorted([0.0] + [(a + b) / 2 for a, b in rows + added] + [road.length])
        gaps = [(pts[i + 1] - pts[i], pts[i]) for i in range(len(pts) - 1)]
        g, start = max(gaps)
        if g <= gap:
            break
        mid = start + g / 2
        added.append((max(0.0, mid - length_m / 2), min(road.length, mid + length_m / 2)))
    if added:
        new = pd.DataFrame(added, columns=["s_start_m", "s_end_m"])
        new["s_mid_m"] = (new.s_start_m + new.s_end_m) / 2
        new["length_m"] = new.s_end_m - new.s_start_m
        i = road.idx(new.s_mid_m.to_numpy())
        new["x"] = road.df.x.to_numpy()[i] if "x" in road.df else np.nan
        new["y"] = road.df.y.to_numpy()[i] if "y" in road.df else np.nan
        new["assumed"], new["irc_added"] = True, True
        po = new if po.empty else pd.concat([po, new], ignore_index=True)
    po = po.sort_values("s_start_m").reset_index(drop=True)
    po["id"] = range(1, len(po) + 1)
    return po


def save_pullouts(road, pullouts, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pullouts.to_csv(out / "pullouts.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    x, y = road.df.x.to_numpy(), road.df.y.to_numpy()
    ax.plot(x, y, color="0.7", lw=1.5, label="road")
    ax.scatter(x[road.blind], y[road.blind], s=2, color="tab:red", label="blind")
    ax.scatter(pullouts.x, pullouts.y, s=60, marker="s", color="tab:green", zorder=3, label="assumed pull-out")
    for _, p in pullouts.iterrows():
        ax.annotate(f"P{p.id}", (p.x, p.y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title("Assumed pull-outs (real locations unknown)")
    ax.legend(loc="best", fontsize=8)
    fig.savefig(out / "pullouts_map.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--road-dir")
    g.add_argument("--speed", type=int, help="30 -> outputs/devimane_to7.3km_v30")
    ap.add_argument("--min-radius", type=float, default=150.0)
    ap.add_argument("--min-len", type=float, default=15.0)
    ap.add_argument("--spacing", type=float, default=300.0)
    ap.add_argument("--max-len", type=float, default=30.0)
    a = ap.parse_args()
    d = Path(a.road_dir) if a.road_dir else road_dir_for_speed(a.speed)
    road = load_road(d)
    p = choose_pullouts(road, a.min_radius, a.min_len, a.spacing, a.max_len)
    save_pullouts(road, p, d)
    gaps = np.diff(p.s_mid_m)
    print(f"{len(p)} assumed pull-outs; spacing min/median/max = "
          f"{gaps.min():.0f}/{np.median(gaps):.0f}/{gaps.max():.0f} m; >=20 m long: {(p.length_m >= 20).sum()}"
          f" -> {d / 'pullouts.csv'}")


if __name__ == "__main__":
    main()
