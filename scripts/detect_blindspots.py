"""Find blind spots on a downloaded (or synthetic) road.

    python scripts/detect_blindspots.py --road synthetic_ghat
    python scripts/detect_blindspots.py --road devimane --speed 30 --setback 3

Writes to outputs/<road>_v<speed>/  (or outputs/<road>_to<km>km_v<speed>/ with --to-km),
e.g. outputs/devimane_to7.3km_v20/ :
  segments.csv   one row per 5 m of road with curvature, gradient, visible distance, blind flag
  blindspots.csv one row per blind stretch (where, how long, why)
  hairpins.csv   detected hairpins
  summary.json   headline numbers and the assumptions used
  map.png, profile.png, blindspots.geojson (open in QGIS)
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.blindspots import available_sight, blind_stretches, sensitivity  # noqa: E402
from ghat.config import DetectionParams  # noqa: E402
from ghat.geometry import compute_geometry, find_hairpins  # noqa: E402
from ghat.plots import plot_map, plot_profile  # noqa: E402


def geojson(stretches, hairpins):
    feats = []
    for _, r in stretches.iterrows():
        feats.append({"type": "Feature",
                      "geometry": {"type": "LineString",
                                   "coordinates": [[r.lon_start, r.lat_start], [r.lon_end, r.lat_end]]},
                      "properties": {"kind": "blind_stretch", "id": int(r.stretch_id),
                                     "length_m": round(r.length_m, 1), "min_asd_m": round(r.min_asd_m, 1),
                                     "cause": r.cause}})
    for _, h in hairpins.iterrows():
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [h.lon, h.lat]},
                      "properties": {"kind": "hairpin", "id": int(h.hairpin_id),
                                     "turn_deg": round(h.turn_deg, 0), "min_radius_m": round(h.min_radius_m, 1)}})
    return {"type": "FeatureCollection", "features": feats}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--road", required=True, help="name used when the road was saved (data/roads/<name>.csv)")
    ap.add_argument("--speed", type=float, help="design speed km/h (default 30)")
    ap.add_argument("--setback", type=float, help="metres from centreline to hillside on bend insides (default 3)")
    ap.add_argument("--z-smooth", type=float, help="elevation smoothing in metres (default 25)")
    ap.add_argument("--no-vertical", action="store_true", help="ignore elevation, check bends only")
    ap.add_argument("--to-km", type=float,
                    help="only report the road up to this distance, e.g. 7.3 for the climb only "
                         "(sight is still worked out on the whole road); writes to outputs/<road>_to<km>km_v<speed>")
    args = ap.parse_args()

    p = DetectionParams()
    if args.speed:
        p = replace(p, design_speed_kmh=args.speed)
    if args.setback:
        p = replace(p, setback_m=args.setback)
    if args.z_smooth is not None:
        p = replace(p, z_smooth_sigma_m=args.z_smooth)
    if args.no_vertical:
        p = replace(p, use_vertical=False)

    src = ROOT / "data" / "roads" / f"{args.road}.csv"
    if not src.exists():
        sys.exit(f"{src} not found. Run fetch_road.py or make_synthetic.py first.")
    raw = pd.read_csv(src)
    meta_path = src.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("synthetic") and args.z_smooth is None:
        # the test road has exact (not satellite) elevation, so it needs far less smoothing
        p = replace(p, z_smooth_sigma_m=8.0)

    geom = compute_geometry(raw["lon"], raw["lat"], raw["elev_m"], p)
    hairpins = find_hairpins(geom, p)
    res = available_sight(geom, p)
    s_max, label = None, args.road
    speed_tag = f"_v{p.design_speed_kmh:g}"  # runs at different speeds go to different folders
    if args.to_km is not None:
        s_max = args.to_km * 1000
        if s_max >= geom["s_m"].iloc[-1]:
            sys.exit(f"--to-km {args.to_km} is beyond the end of the road "
                     f"({geom['s_m'].iloc[-1] / 1000:.2f} km).")
        # cut AFTER the sight calculation, so the view past the cut is the real road
        res = res[res["s_m"] <= s_max].reset_index(drop=True)
        hairpins = hairpins[hairpins["s_start_m"] <= s_max].reset_index(drop=True)
        label = f"{args.road}_to{args.to_km:g}km"
    label += speed_tag
    stretches = blind_stretches(res, hairpins, p)
    sens = sensitivity(geom, hairpins, p, s_max=s_max)

    out = ROOT / "outputs" / label
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "segments.csv", index=False)
    stretches.to_csv(out / "blindspots.csv", index=False)
    hairpins.to_csv(out / "hairpins.csv", index=False)
    (out / "blindspots.geojson").write_text(json.dumps(geojson(stretches, hairpins)))

    length = res["s_m"].iloc[-1] + p.spacing_m
    blind_len = float(res["blind"].sum() * p.spacing_m)
    summary = {
        "road": args.road, "synthetic": bool(meta.get("synthetic", False)),
        "reported_up_to_km": args.to_km,
        "length_km": round(length / 1000, 2), "hairpins": int(len(hairpins)),
        "blind_stretches": int(len(stretches)),
        "blind_length_m": round(blind_len, 0), "blind_share_pct": round(100 * blind_len / length, 1),
        "has_elevation": bool(geom["z_m"].notna().all()),
        "assumptions": p.as_dict(),
        "sensitivity_to_setback": sens.round(1).to_dict(orient="records"),
        "caveats": [
            "Setback (hillside distance) is assumed, not measured.",
            "Elevation comes from a coarse terrain model; crest results are tentative.",
            "Reaction time and friction are textbook defaults; check against IRC:52 tables.",
            "The first and last ~250 m of a stretch have unknown visibility beyond the ends.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    title = f"{label}: {len(hairpins)} hairpins, {summary['blind_share_pct']}% of road blind"
    plot_map(res, hairpins, title, out / "map.png")
    plot_profile(res, title, out / "profile.png")

    print(f"\nRoad {label}: {summary['length_km']} km, {len(hairpins)} hairpins")
    print(f"Blind: {summary['blind_length_m']:.0f} m ({summary['blind_share_pct']}%) in {len(stretches)} stretches")
    print("\nHow the answer changes if the hillside is nearer or farther from the road:")
    print(sens.round(1).to_string(index=False))
    print(f"\nFiles written to {out}")


if __name__ == "__main__":
    main()
