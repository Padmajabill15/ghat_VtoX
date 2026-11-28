"""Rule-based decide() on meetings.csv: regret/accuracy per road (rule needs no training), next to majority/logreg
from outputs/ml/results.csv. SIMULATOR LABELS ON ASSUMED PARAMETERS, NOT REAL TRAFFIC.
python scripts/eval_rule.py [--rules]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat.dataset import ACTIONS  # noqa: E402
from ghat.explain import decide_frame  # noqa: E402

df = pd.read_csv(ROOT / "data" / "datasets" / "meetings.csv")
df = df[df.n_actions >= 2].reset_index(drop=True)
res = pd.read_csv(ROOT / "outputs" / "ml" / "results.csv")
act1, _ = decide_frame(df, version=1)
act, rule = decide_frame(df)
assert all(a in ACTIONS for a in act)
costs = df[[f"cost_{a}" for a in ACTIONS]].to_numpy()
reg = costs[np.arange(len(df)), [ACTIONS.index(a) for a in act]] - df.label_cost.to_numpy()
assert not np.isnan(reg).any(), "rule picked an infeasible action"
reg1 = costs[np.arange(len(df)), [ACTIONS.index(a) for a in act1]] - df.label_cost.to_numpy()
df["reg1"], df["acc1"] = reg1, act1 == df.label.to_numpy()
df["reg"], df["acc"], df["rule"] = reg, (act == df.label.to_numpy()), rule
rows = []
for road, g in df.groupby("road", sort=False):
    r = {"road": road, "n": len(g), "v2_regret": g.reg.mean(), "v2_acc": g.acc.mean(),
         "v1_regret": g.reg1.mean(), "v1_acc": g.acc1.mean()}
    for m in ("majority", "logreg"):
        x = res[(res.held_out_road == road) & (res.method == m)].iloc[0]
        r[f"{m}_regret"], r[f"{m}_acc"] = x.regret_s, x.accuracy
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string(index=False))
if "--rules" in sys.argv:
    print(df.groupby("rule").agg(n=("reg", "size"), regret=("reg", "mean"), acc=("acc", "mean")).round(3))
