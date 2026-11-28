"""Sanity checks on the who-yields models. SIMULATOR LABELS ON ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/ml_checks.py cv          # random 5-fold CV inside each road (majority, logreg, xgboost)
python scripts/ml_checks.py stability --per-road 100
                                        # re-label a sample per road under 3 other random futures; each finished
                                        # meeting is appended to outputs/ml/check_label_stability_n<N>.csv at once
Only meetings with a real choice (n_actions >= 2).
"""
import argparse
import csv
import queue
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ghat.dataset import ACTIONS, DatasetSim, candidate_actions, label_by_counterfactual  # noqa: E402
from ghat.sim import SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from make_dataset import ROADS  # noqa: E402
from train_models import baselines, models  # noqa: E402

DATA = ROOT / "data" / "datasets" / "meetings.csv"
OUT = ROOT / "outputs" / "ml"


def load():
    df = pd.read_csv(DATA)
    return df[df.n_actions >= 2].reset_index(drop=True)


# ---------- check 1 ----------
def cv(a):
    df, rows = load(), []
    for road, g in df.groupby("road", sort=False):
        g = g.reset_index(drop=True)
        pred = {m: np.empty(len(g), object) for m in ("majority", "logreg", "xgboost")}
        for tr, te in KFold(5, shuffle=True, random_state=0).split(g):
            train, test = g.iloc[tr], g.iloc[te]
            p = {**baselines(train, test), **models(train, test)}
            for m in pred:
                pred[m][te] = p[m]
        costs = g[[f"cost_{x}" for x in ACTIONS]].to_numpy()
        for m, p in pred.items():
            ci = np.array([ACTIONS.index(x) for x in p])
            rows.append(dict(road=road, method=m, n=len(g), accuracy=(p == g.label.to_numpy()).mean(),
                             regret_s=(costs[np.arange(len(g)), ci] - g.label_cost.to_numpy()).mean()))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "check_cv_within_road.csv", index=False)
    print("Check 1: random 5-fold CV WITHIN each road (meetings of one road in both train and test)")
    print(res.pivot(index="method", columns="road", values=["accuracy", "regret_s"]).round(2).to_string())


# ---------- check 3 ----------
class StabilitySim(DatasetSim):
    """Labels only the target meetings, once per replay seed (None = the original random future)."""

    def __init__(self, *args, targets=(), seeds=(None,), **kw):
        super().__init__(*args, **kw)
        self.targets, self.seeds = set(targets), list(seeds)

    def _before_decide(self, ctx, i):
        v, o = ctx["pairs"][i]
        k = self.key(v, o)
        if k not in self.targets or k in self.labelled or not self.will_decide(v, o):
            return
        self.labelled.add(k)
        A, B = (v, o) if v.dir == self.up_dir else (o, v)
        acts = candidate_actions(self, A, B)
        row = dict(road=self.road_id, seed=self.p.seed, a_vid=A.vid, b_vid=B.vid, t_s=self.t)
        for s in self.seeds:
            self.replay_seed = s
            r = label_by_counterfactual(self, ctx, i, A, B, acts)
            tag = "orig" if s is None else f"r{s}"
            row[f"label_{tag}"] = r["label"]
            row.update({f"cost_{n}_{tag}": r[f"cost_{n}"] for n in ACTIONS})
        self.replay_seed = None
        self.rows.append(row)


def stab_job(args):
    road_id, seed, keys, a, q = args
    d = ROOT / ROADS[road_id]
    road = load_road(d, verbose=False)
    po = pd.read_csv(d / "pullouts.csv")
    hp = pd.read_csv(d / "hairpins.csv")
    rsu = tuple(float(x) for x in (hp.s_start_m + hp.s_end_m) / 2)
    p = SimParams(mode="v2v_rsu", seed=seed, duration_s=3600.0, arrival_rate_vph=a.rate, speed_kmh=30, rsu_s=rsu)
    sim = StabilitySim(road, po, p, meet_gap_m=300.0, horizon_s=900.0, targets=keys,
                       seeds=[None, *a.extra_seeds])
    sim.road_id = road_id
    t_last = max(t for _, t in keys.values())
    sent = 0
    while sim.t <= t_last + 1e-9 and len(sim.rows) < len(keys):
        sim.step()
        while sent < len(sim.rows):            # hand each finished meeting to the writer right away
            q.put(sim.rows[sent])
            sent += 1
    return sent


def stability(a):
    df = load()
    sample = pd.concat([g.sample(min(a.per_road, len(g)), random_state=0) for _, g in df.groupby("road", sort=False)])
    label = {(r.road, int(r.seed), int(r.a_vid), int(r.b_vid)): r.label for r in sample.itertuples()}
    tags = ["orig"] + [f"r{s}" for s in a.extra_seeds]
    fields = ["road", "seed", "a_vid", "b_vid", "t_s", "label"] + [
        c for t in tags for c in [f"label_{t}"] + [f"cost_{n}_{t}" for n in ACTIONS]]
    path = OUT / f"check_label_stability_n{a.per_road}.csv"
    total, done = len(sample), 0
    with Manager() as mgr, ProcessPoolExecutor(a.workers) as ex, open(path, "w", newline="") as fh:
        q = mgr.Queue()
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        futs = [ex.submit(stab_job, (road, int(seed), {
            (min(r.a_vid, r.b_vid), max(r.a_vid, r.b_vid)): (r.Index, r.t_s) for r in g.itertuples()}, a, q))
            for (road, seed), g in sample.groupby(["road", "seed"], sort=False)]
        while True:
            try:
                row = q.get(timeout=5)
            except queue.Empty:
                if all(f.done() for f in futs) and q.empty():
                    break
                continue
            row["label"] = label[(row["road"], row["seed"], row["a_vid"], row["b_vid"])]
            w.writerow(row)
            fh.flush()
            done += 1
            print(f"done {done}/{total}", flush=True)
        for f in futs:
            f.result()                          # re-raise any worker error
    res = pd.read_csv(path)
    print(f"-> {path}")
    extra = [f"label_r{s}" for s in a.extra_seeds]
    res["reproduced"] = res.label_orig == res.label
    res["stable_all4"] = res[extra].eq(res.label_orig, axis=0).all(axis=1)
    res["orig_wins_majority"] = res[extra].eq(res.label_orig, axis=0).sum(axis=1) >= 2
    print(f"Check 3: best action under the original + {len(extra)} other random futures "
          f"(replay seeds {a.extra_seeds}), same snapshot")
    t = res.groupby("road", sort=False).agg(n=("label", "size"), reproduced=("reproduced", "mean"),
                                           stable_all4=("stable_all4", "mean"),
                                           orig_label_in_ge3_of_4=("orig_wins_majority", "mean"))
    print(t.round(2).to_string())
    if len(res) < total:
        print(f"  warning: {total - len(res)} sampled meetings not re-found")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("check", choices=["cv", "stability"])
    ap.add_argument("--per-road", "--n", dest="per_road", type=int, default=200,
                    help="stability: meetings sampled per road")
    ap.add_argument("--extra-seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    ap.add_argument("--rate", type=float, default=30.0, help="must match the dataset (make_dataset --rate)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cv(a) if a.check == "cv" else stability(a)


if __name__ == "__main__":
    main()
