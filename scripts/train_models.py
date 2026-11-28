"""Who-yields models, leave-one-road-out. SIMULATOR LABELS ON ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/train_models.py            # reads data/datasets/meetings.csv
Only meetings with a real choice (n_actions >= 2). Each fold trains on two roads and tests on the third.
Predictions are always restricted to feasible actions. Metrics per held-out road: accuracy (= label) and
regret (cost of predicted action - best cost, mean), with 95% bootstrap CIs over that road's meetings.
Writes outputs/ml/results.csv and outputs/ml/regret_by_road.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.dataset import ACTIONS  # noqa: E402

VTYPES = ["car", "truck", "bus", "ambulance"]
NUMERIC = ["a_heavy", "b_heavy", "a_speed", "b_speed", "gap_m", "a_vis", "b_vis", "a_grad", "b_grad",
           "curv_mid", "curv_max", "blind_mid", "blind_between", "a_blind", "b_blind",
           *[f"{t}_po_{s}_{k}" for t in "ab" for s in ("ahead", "behind") for k in ("m", "len")],
           "a_rsu", "b_rsu", "rsu_link", "a_queue", "b_queue", "a_convoy", "b_convoy",
           *[f"feasible_{a}" for a in ACTIONS]]
NO_PO_M = 2000.0           # "no usable pull-out" distance fill
METHODS = ["majority", "uphill_first", "priority_yaml", "always_behind", "logreg", "xgboost"]
REFERENCES = ["random_uniform", "oracle"]   # bounds: expected regret of a uniform-random feasible action; perfect
N_BOOT, SEED = 2000, 0


def featurize(df):
    X = df[NUMERIC].copy()
    for c in X:
        if c.endswith("_m") and "_po_" in c:
            X[c] = X[c].fillna(NO_PO_M)
        elif c.endswith("_len"):
            X[c] = X[c].fillna(0.0)
    for t in "ab":
        for v in VTYPES:
            X[f"{t}_is_{v}"] = (df[f"{t}_type"] == v).astype(int)
    return X.astype(float)


def feasible(df):
    return df[[f"feasible_{a}" for a in ACTIONS]].to_numpy(bool)


def pick(scores, feas):
    """Highest-scoring feasible action per row."""
    s = np.where(feas, scores, -np.inf)
    return np.array(ACTIONS)[s.argmax(axis=1)]


def yield_time(df, tag, side):
    """Rough time to get clear (sim's own estimate): drive ahead at 3 m/s, reverse at 1.5 m/s."""
    return df[f"{tag}_po_{side}_m"].fillna(NO_PO_M) / (3.0 if side == "ahead" else 1.5)


def baselines(train, test):
    feas = feasible(test)
    freq = train.label.value_counts().reindex(ACTIONS, fill_value=0).to_numpy(float)
    rank = np.tile(freq, (len(test), 1))                       # fallback order: training frequency
    out = {"majority": pick(rank, feas)}
    # uphill goes first: B (downhill) yields by its quicker option; else A does
    sc = np.stack([-yield_time(test, "a", "ahead") - 1e4, -yield_time(test, "a", "behind") - 1e4,
                   -yield_time(test, "b", "ahead"), -yield_time(test, "b", "behind")], axis=1)
    out["uphill_first"] = pick(sc, feas)
    out["priority_yaml"] = test.prio_action.to_numpy()
    # always reverse: whichever vehicle has the nearer pull-out behind; no reverse possible -> majority order
    sc = np.stack([rank[:, 0] - 1e6, -test.a_po_behind_m.fillna(NO_PO_M),
                   rank[:, 2] - 1e6, -test.b_po_behind_m.fillna(NO_PO_M)], axis=1)
    out["always_behind"] = pick(sc, feas)
    return out


def proba_full(classes, p):
    full = np.zeros((p.shape[0], len(ACTIONS)))
    for j, c in enumerate(classes):
        full[:, ACTIONS.index(c)] = p[:, j]
    return full


def models(train, test):
    Xtr, Xte, feas = featurize(train), featurize(test), feasible(test)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    lr.fit(Xtr, train.label)
    out = {"logreg": pick(proba_full(list(lr.classes_), lr.predict_proba(Xte)), feas)}
    y = train.label.map(ACTIONS.index).to_numpy()
    booster = xgb.train(dict(objective="multi:softprob", num_class=len(ACTIONS), max_depth=3, eta=0.1,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=2, seed=SEED, nthread=4),
                        xgb.DMatrix(Xtr, label=y), num_boost_round=200)
    out["xgboost"] = pick(booster.predict(xgb.DMatrix(Xte)), feas)
    return out


def boot_ci(x, rng):
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "datasets" / "meetings.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "ml"))
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    df = df[df.n_actions >= 2].reset_index(drop=True)
    roads = list(dict.fromkeys(df.road))
    print(f"features ({len(featurize(df.head(1)).columns)}): {', '.join(featurize(df.head(1)).columns)}")

    rng, rows = np.random.default_rng(SEED), []
    for held in roads:
        train, test = df[df.road != held], df[df.road == held]
        assert not set(train.road) & set(test.road)
        preds = {**baselines(train, test), **models(train, test)}
        costs = test[[f"cost_{x}" for x in ACTIONS]].to_numpy()
        for m in METHODS + REFERENCES:
            if m == "random_uniform":       # exact expectation over the feasible actions, not a sample
                acc = 1.0 / test.n_actions.to_numpy()
                reg = np.nanmean(costs, axis=1) - test.label_cost.to_numpy()
            elif m == "oracle":
                acc, reg = np.ones(len(test)), np.zeros(len(test))
            else:
                p = preds[m]
                ci = np.array([ACTIONS.index(x) for x in p])
                acc = (p == test.label.to_numpy()).astype(float)
                reg = costs[np.arange(len(test)), ci] - test.label_cost.to_numpy()
            assert not np.isnan(reg).any(), f"{m} picked an infeasible action"
            (alo, ahi), (rlo, rhi) = boot_ci(acc, rng), boot_ci(reg, rng)
            rows.append(dict(held_out_road=held, method=m, n_meetings=len(test), n_train=len(train),
                             accuracy=acc.mean(), acc_lo=alo, acc_hi=ahi, regret_s=reg.mean(),
                             regret_lo=rlo, regret_hi=rhi))
    res = pd.DataFrame(rows).round(4)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "results.csv", index=False)
    plot(res[res.method.isin(METHODS)], roads, out / "regret_by_road.png")

    print("CI-separated differences (non-overlapping 95% bootstrap CIs):")
    for held, g in res.groupby("held_out_road", sort=False):
        g = g.set_index("method")
        for metric, lo, hi in (("regret_s", "regret_lo", "regret_hi"), ("accuracy", "acc_lo", "acc_hi")):
            sep = [f"{x}<{y}" for x in METHODS for y in METHODS
                   if x != y and g.at[x, hi] < g.at[y, lo]]
            print(f"  {held} {metric}: {'; '.join(sep) if sep else 'none'}")
    print(f"-> {out / 'results.csv'}  (simulator labels on assumed parameters, not real traffic)")


def plot(res, roads, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.8 / len(METHODS)
    for j, (m, c) in enumerate(zip(METHODS, colors)):
        g = res[res.method == m].set_index("held_out_road").reindex(roads)
        x = np.arange(len(roads)) + (j - (len(METHODS) - 1) / 2) * w
        ax.bar(x, g.regret_s, width=w, color=c, edgecolor="white", linewidth=2, label=m.replace("_", " "))
        ax.errorbar(x, g.regret_s, yerr=[g.regret_s - g.regret_lo, g.regret_hi - g.regret_s],
                    fmt="none", ecolor=ink, elinewidth=1, capsize=2)
    n = res.drop_duplicates("held_out_road").set_index("held_out_road").n_meetings
    ax.set_xticks(range(len(roads)), [f"{r}\n(test n={n[r]})" for r in roads], color=ink, fontsize=9)
    ax.set_ylabel("Mean regret (cost units, ~seconds of waiting)", color=muted, fontsize=9)
    ax.set_title("Regret on the held-out road (lower is better; whiskers = 95% bootstrap CI)",
                 loc="left", fontsize=10, color=ink)
    ax.tick_params(axis="y", labelsize=8, colors=muted)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.text(0.01, 0.01, "Simulator labels on assumed parameters, not real traffic. Train on two roads, test on the third.",
             fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
