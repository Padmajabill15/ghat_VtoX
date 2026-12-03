"""Road surface (gravel, unpaved, potholes...) along a road from OpenStreetMap 'surface' / 'smoothness' tags.
Needs internet once:   python scripts/fetch_surface.py --road-dir outputs/agumbe_v30
Saves <road dir>/surface.csv. Untagged road is ASSUMED asphalt. Data (c) OpenStreetMap contributors (ODbL)."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ghat.conditions import fetch_surface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--road-dir", required=True)
a = ap.parse_args()
d = Path(a.road_dir)
seg = pd.read_csv(d / "segments.csv")
df = fetch_surface(seg)
df.to_csv(d / "surface.csv", index=False)
print(f"{len(df)} non-asphalt stretches saved to {d / 'surface.csv'}")
print(df.to_string(index=False) if len(df) else "OpenStreetMap has no gravel/unpaved/bad-surface tags on this road.")
