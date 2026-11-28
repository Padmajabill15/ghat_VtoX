"""Download one ghat road (centreline + elevation) from free online sources.

Run on your laptop with internet on. Examples (PowerShell, from D:\\ghat-v2x):

  # pick the road by its reference tag, inside a circle around a named place
  python scripts/fetch_road.py --name devimane --place "Devimane Ghat, Karnataka" --ref "NH 766E" --dist 4000

  # or pick it with two points (right-click a map to copy lat,lon)
  python scripts/fetch_road.py --name myghat --start 14.5000,74.5500 --end 14.5300,74.5800 --dist 5000

Results: data/roads/<name>.csv and <name>.json
Always open the result on openstreetmap.org and check it is the road you wanted.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat import osm  # noqa: E402
from ghat.elevation import fetch_elevation  # noqa: E402
from ghat.geometry import cumulative_s, to_xy  # noqa: E402


def parse_pt(txt):
    a, b = txt.split(",")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="short name for the output files, e.g. devimane")
    ap.add_argument("--place", help="place name used to find the search centre (uses OpenStreetMap geocoder)")
    ap.add_argument("--center", help="search centre as lat,lon (instead of --place)")
    ap.add_argument("--ref", help='road reference tag, e.g. "NH 766E"')
    ap.add_argument("--start", help="start point lat,lon")
    ap.add_argument("--end", help="end point lat,lon")
    ap.add_argument("--dist", type=float, default=4000, help="search radius in metres (default 4000)")
    ap.add_argument("--elev-step", type=float, default=30, help="metres between elevation samples")
    args = ap.parse_args()

    out = ROOT / "data" / "roads"
    out.mkdir(parents=True, exist_ok=True)

    # 1. search centre
    if args.start and args.end:
        s0, e0 = parse_pt(args.start), parse_pt(args.end)
        center = ((s0[0] + e0[0]) / 2, (s0[1] + e0[1]) / 2)
    elif args.center:
        center = parse_pt(args.center)
    elif args.place:
        center = osm.geocode(args.place)
        print(f"Geocoded '{args.place}' -> {center}")
    else:
        sys.exit("Give --place or --center, or both --start and --end.")

    # 2. road geometry
    print(f"Downloading road network within {args.dist:.0f} m of {center} ...")
    G = osm.download_graph(center[0], center[1], args.dist, cache_dir=ROOT / "data" / "cache")
    if args.start and args.end:
        lon, lat = osm.path_by_points(G, parse_pt(args.start), parse_pt(args.end))
    elif args.ref:
        lon, lat = osm.path_by_ref(G, args.ref)
    else:
        sys.exit("Give --ref, or both --start and --end.")

    x, y, _ = to_xy(lon, lat)
    s = cumulative_s(x, y)
    print(f"Road found: {s[-1] / 1000:.2f} km, {len(lon)} points")

    # 3. elevation (sampled every ~30 m, interpolated onto every point)
    elev, source = np.full(len(lon), np.nan), "none"
    try:
        s_samp = np.unique(np.r_[np.arange(0, s[-1], args.elev_step), s[-1]])
        lo_s, la_s = np.interp(s_samp, s, lon), np.interp(s_samp, s, lat)
        z_samp, source = fetch_elevation(lo_s, la_s)
        ok = np.isfinite(z_samp)
        elev = np.interp(s, s_samp[ok], z_samp[ok])
        print(f"Elevation from {source}: {np.nanmin(elev):.0f} to {np.nanmax(elev):.0f} m")
    except Exception as e:
        print(f"WARNING: elevation failed ({e}). Saving without elevation; "
              "the detector will check bends only.")

    pd.DataFrame({"s_m": s, "lon": lon, "lat": lat, "elev_m": elev}).to_csv(out / f"{args.name}.csv", index=False)
    meta = {"name": args.name, "synthetic": False, "elevation_source": source,
            "osm_credit": "Road data (c) OpenStreetMap contributors, ODbL",
            "query": {k: v for k, v in vars(args).items() if v is not None},
            "downloaded": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / f"{args.name}.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {out / (args.name + '.csv')}")


if __name__ == "__main__":
    main()
