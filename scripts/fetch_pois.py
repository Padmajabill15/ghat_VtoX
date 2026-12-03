"""Download fuel stations and tourist places near a road from OpenStreetMap (needs internet, run once per road).

    python scripts/fetch_pois.py --road-dir outputs/agumbe_v30 --radius 5000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat.pois import fetch, save  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--road-dir", required=True)
    ap.add_argument("--radius", type=float, default=5000.0, help="metres from the road (default 5000)")
    a = ap.parse_args()
    road = load_road(Path(a.road_dir), verbose=False)
    if "lat" not in road.df:
        sys.exit("This road has no lat/lon columns (synthetic road?), so places cannot be matched to it.")
    p = fetch(road.df, a.radius)
    save(p, a.road_dir)
    print(f"{(p.category == 'fuel').sum()} fuel stations, {(p.category == 'tourist').sum()} tourist places within "
          f"{a.radius / 1000:.0f} km -> {Path(a.road_dir) / 'pois.csv'}")
    print(p.to_string(index=False, max_rows=40))
    print("Place data (c) OpenStreetMap contributors (ODbL).")


if __name__ == "__main__":
    main()
