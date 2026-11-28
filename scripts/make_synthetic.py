"""Create the synthetic test road (no internet needed).

    python scripts/make_synthetic.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.synth import make_synthetic_ghat  # noqa: E402

out = ROOT / "data" / "roads"
out.mkdir(parents=True, exist_ok=True)
df, meta = make_synthetic_ghat()
df.to_csv(out / "synthetic_ghat.csv", index=False)
(out / "synthetic_ghat.json").write_text(json.dumps(meta, indent=2))
print(f"Wrote {out / 'synthetic_ghat.csv'}  ({len(df)} points, {df['s_m'].iloc[-1] / 1000:.1f} km)")
print("This road is SYNTHETIC (made up) and is only for testing the code.")
