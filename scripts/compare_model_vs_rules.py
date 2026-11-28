"""Fair comparison: learned models vs simple rules for who-yields. SIMULATOR LABELS ON ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/compare_model_vs_rules.py [--repeats 5]
Two splits, both without leakage between meetings of the same simulated hour (a "run" = road + seed):
  A  leave-one-road-out (train on two roads, test on the third)
  B  grouped 5-fold over runs, repeated with different random groupings (same road may be in train and test)
Methods: majority, uphill_first, priority_yaml, always_behind, rule v1, rule v2 (ghat/explain.py), logreg, xgboost, random, oracle.
Regret = cost of the chosen action minus the best action's cost (lower is better). Confidence intervals resample whole runs.
Also: paired difference (method minus rule v2) with a run-level bootstrap interval, and where each model loses.
Writes outputs/ml/model_vs_rules.csv and outputs/ml/model_vs_rules.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ghat.dataset import ACTIONS  # noqa: E402
from ghat.explain import decide_frame  # noqa: E402
from train_models import baselines, models  # noqa: E402

N_BOOT = 4000


def preds_for(train, test):
    p = {**baselines(train, test), **models(train, test)}
    p["rule_v1"] = np.array(decide_frame(test, version=1)[0])
    p["rule_v2"] = np.array(decide_frame(test)[0])
    return p


def regrets(df, preds):
    costs = df[[f"cost_{a}" for a in ACTIONS]].to_numpy()
    out = {}
    for m, p in preds.items():
        ci = np.array([ACTIONS.index(x) for x in p])
        r = costs[np.arange(len(df)), ci] - df.label_cost.to_numpy()
        assert not np.isnan(r).any(), f"{m} chose an infeasible action"
        out[m] = r
    out["random"] = np.nanmean(costs, axis=1) - df.label_cost.to_numpy()
    out["oracle"] = np.zeros(len(df))
    return out


def accuracy(df, preds):
    out = {m: (p == df.label.to_numpy()).astype(float) for m, p in preds.items()}
    out["random"] = 1.0 / df.n_actions.to_numpy()
    out["oracle"] = np.ones(len(df))
    return out


def cluster_ci(x, g, rng):
    """Mean and 95% interval of x, resampling whole groups g."""
    ug, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, weights=x), np.bincount(inv)
    idx = rng.integers(0, len(ug), (N_BOOT, len(ug)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "data" / "datasets" / "meetings.csv")
    df = df[df.n_actions >= 2].reset_index(drop=True)
    run = (df.road + "_" + df.seed.astype(str)).to_numpy()
    rng = np.random.default_rng(0)
    N = len(df)

    # A: leave-one-road-out
    regA, accA, predA = {}, {}, {}
    for held in dict.fromkeys(df.road):
        te = (df.road == held).to_numpy()
        p = preds_for(df[~te], df[te])
        r, ac = regrets(df[te], p), accuracy(df[te], p)
        for m in r:
            regA.setdefault(m, np.zeros(N))[te] = r[m]
            accA.setdefault(m, np.zeros(N))[te] = ac[m]
        for m in p:
            predA.setdefault(m, np.empty(N, dtype=object))[te] = p[m]
    # B: grouped 5-fold, repeated
    runs = np.unique(run)
    regB = {}
    accB = {}
    for rep in range(a.repeats):
        perm = np.random.default_rng(100 + rep).permutation(len(runs))
        fold_of = {runs[i]: k % 5 for k, i in enumerate(perm)}
        f = np.array([fold_of[x] for x in run])
        rr, aa = {}, {}
        for k in range(5):
            te = f == k
            p = preds_for(df[~te], df[te])
            r, ac = regrets(df[te], p), accuracy(df[te], p)
            for m in r:
                rr.setdefault(m, np.zeros(N))[te] = r[m]
                aa.setdefault(m, np.zeros(N))[te] = ac[m]
        for m in rr:
            regB.setdefault(m, []).append(rr[m])
            accB.setdefault(m, []).append(aa[m])
    regB = {m: np.mean(v, axis=0) for m, v in regB.items()}      # per-meeting average over repeats
    accB = {m: np.mean(v, axis=0) for m, v in accB.items()}

    order = ["oracle", "rule_v2", "rule_v1", "xgboost", "logreg", "uphill_first", "priority_yaml", "majority",
             "always_behind", "random"]
    rows, md = [], ["# Learned models vs simple rules (simulated meetings, assumed parameters)\n",
                    f"{N} meetings that had a real choice, from {len(runs)} simulated hours on 3 roads. Regret = cost of the chosen "
                    "action minus the best action (lower is better). 95% intervals resample whole simulated hours.\n"]
    for name, reg, acc in (("A. Leave-one-road-out", regA, accA),
                           (f"B. Grouped 5-fold over hours, {a.repeats} repeats", regB, accB)):
        md += [f"\n## {name}\n", "| method | mean regret | 95% interval | accuracy | vs rule v2: regret difference (95% interval) |",
               "|---|---|---|---|---|"]
        for m in order:
            mu, lo, hi = cluster_ci(reg[m], run, rng)
            d, dlo, dhi = cluster_ci(reg[m] - reg["rule_v2"], run, rng)
            verdict = "" if m in ("rule_v2", "oracle") else (" (model better)" if dhi < 0 else " (rule better)" if dlo > 0 else " (no clear difference)")
            md.append(f"| {m} | {mu:.0f} | {lo:.0f} to {hi:.0f} | {acc[m].mean():.2f} | {d:+.0f} ({dlo:+.0f} to {dhi:+.0f}){verdict} |")
            rows.append(dict(split=name, method=m, regret=mu, lo=lo, hi=hi, accuracy=acc[m].mean(), diff_vs_rule_v2=d,
                             diff_lo=dlo, diff_hi=dhi))
    # where each model loses to rule v2 (split B)
    df["pair"] = [" + ".join(sorted([x, y])) for x, y in zip(df.a_type, df.b_type)]
    md += ["\n## Where the models lose to rule v2 (split B, regret difference, positive = model worse)\n",
           "| vehicle pair | meetings | rule v2 regret | xgboost minus rule | logreg minus rule |", "|---|---|---|---|---|"]
    for pr, g in df.groupby("pair"):
        if len(g) < 30:
            continue
        ix = g.index.to_numpy()
        md.append(f"| {pr} | {len(g)} | {regB['rule_v2'][ix].mean():.0f} | {(regB['xgboost'][ix] - regB['rule_v2'][ix]).mean():+.0f} | "
                  f"{(regB['logreg'][ix] - regB['rule_v2'][ix]).mean():+.0f} |")
    md += ["\nCaveats: rule v2 was designed after looking at all three roads (see ghat/explain.py), so its numbers are slightly optimistic; "
           "the learned models never saw the held-out data. Labels come from the simulator on assumed parameters, so this compares methods inside the simulator only. "
           "Accuracy is low for every method because many actions have near-equal cost. Meetings from the same simulated hour "
           "are correlated, which is why intervals resample hours and splits never separate meetings from one hour."]
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "ml" / "model_vs_rules.csv", index=False)
    (ROOT / "outputs" / "ml" / "model_vs_rules.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
