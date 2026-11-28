"""VANET experiments on the Agumbe road: roadside-unit layouts, radio range, link loss and delay.
All random traffic (20 vehicles/h per direction, 1 h), many seeds. SIMULATED, assumed parameters.

  python scripts/vanet_experiments.py --part 0 --parts 4      # run a slice (writes outputs/vanet_exp_part0.csv)
  python scripts/vanet_experiments.py --summary                # merge slices -> outputs/vanet_summary.md
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat.alerts import driver_warnings, stats  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402

ROAD = "agumbe_v30"
SEEDS = range(1, 7)


def layouts(road, hp):
    mid = [round(float(v)) for v in (hp.s_start_m + hp.s_end_m) / 2]
    L = float(road.length)
    return {"none": (), "hairpins": tuple(mid), "every_500m": tuple(range(250, int(L), 500)),
            "every_250m": tuple(range(125, int(L), 250))}


def jobs():
    out = []
    def add(exp, label, mode, lay="none", seeds=SEEDS, **kw):
        for sd in seeds:
            out.append(dict(exp=exp, label=label, mode=mode, lay=lay, seed=sd, kw=kw))
    # E1 roadside-unit layouts, pure radio (no 200 m design target), strict radio blocking
    add("E1 RSU layouts", "no warning", "no_warning")
    add("E1 RSU layouts", "cautious drivers", "cautious")
    add("E1 RSU layouts", "V2V only", "v2v_no_rsu")
    for lay in ("hairpins", "every_500m", "every_250m"):
        add("E1 RSU layouts", f"V2V + RSU ({lay})", "v2v_rsu", lay)
    # E1b the same with some tolerance for radio through blind road (100 m)
    add("E1b RSU layouts, radio tolerates 100 m of blind road", "V2V only", "v2v_no_rsu", radio_blind_tol_m=100.0)
    for lay in ("hairpins", "every_250m"):
        add("E1b RSU layouts, radio tolerates 100 m of blind road", f"V2V + RSU ({lay})", "v2v_rsu", lay,
            radio_blind_tol_m=100.0)
    # E2 radio range
    for tol in (0.0, 100.0):
        for rng in (100.0, 300.0, 500.0, 1000.0):
            add(f"E2 radio range (blind tolerance {tol:.0f} m)", f"range {rng:.0f} m", "v2v_no_rsu",
                seeds=range(1, 5), v2v_range_m=rng, radio_blind_tol_m=tol)
    # E3 link loss and delay, with the 200 m design target + queue relay, roadside units at the hairpins
    for pl, dl, hd in ((0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (0, 2, 0), (0, 2, 1), (0.3, 2, 1), (0.6, 2, 1)):
        add("E3 link loss and delay (200 m target, queue relay, RSUs at hairpins)",
            f"loss {int(pl*100)}%, delay {dl} s, +{hd} s/hop", "v2v_rsu", "hairpins", seeds=range(1, 4),
            min_warn_m=200.0, queue_gap_m=200.0, p_loss=float(pl), delay_s=float(dl), hop_delay_s=float(hd))
    return out


def run(j):
    t0 = time.time()
    d = ROOT / "outputs" / ROAD
    road, po, hp = load_road(d, verbose=False), pd.read_csv(d / "pullouts.csv"), pd.read_csv(d / "hairpins.csv")
    p = SimParams(mode=j["mode"], seed=j["seed"], duration_s=3600.0, arrival_rate_vph=20.0,
                  rsu_s=layouts(road, hp)[j["lay"]], **j["kw"])
    veh, meet, _ = Sim(road, po, p).run()
    st, dw = stats(meet, veh), driver_warnings(meet, veh)
    return dict(exp=j["exp"], label=j["label"], seed=j["seed"], vehicles=st["vehicles"], meetings=st["meetings"],
                collisions=st["collisions"], near_misses=st["near_misses"], deadlocks=st["deadlocks"],
                warned=st["warned_meetings"], warn_gap_mean=np.mean([w["gap_m"] for w in dw]) if dw else np.nan,
                secs=round(time.time() - t0, 1))


def summary():
    d = pd.read_csv(ROOT / "outputs" / "vanet_exp.csv")
    keys = {(j["exp"], j["label"], j["seed"]) for j in jobs()}
    d = d[[k in keys for k in zip(d.exp, d.label, d.seed)]]
    out = ["# VANET experiments (simulated, assumed parameters)\n",
           f"Agumbe road, random traffic 20 vehicles/h per direction, 1 h per run. {len(d)} runs.\n"]
    for exp, g in d.groupby("exp", sort=True):
        t = g.groupby("label", sort=False).agg(runs=("seed", "count"), meetings=("meetings", "mean"),
            collisions=("collisions", "mean"), near_misses=("near_misses", "mean"), deadlocks=("deadlocks", "mean"),
            warned=("warned", "mean"), warn_gap_m=("warn_gap_mean", "mean")).round(1)
        t["warned_%"] = (100 * t.warned / t.meetings).round(0)
        out += [f"\n## {exp}\n", "| setup | runs | meetings | collisions | near-misses | deadlocks | warned % | mean warning distance (m) |",
                "|---|---|---|---|---|---|---|---|"]
        for lab, r in t.iterrows():
            out.append(f"| {lab} | {int(r.runs)} | {r.meetings} | {r.collisions} | {r.near_misses} | {r.deadlocks} | "
                       f"{'-' if np.isnan(r['warned_%']) else int(r['warned_%'])} | "
                       f"{'-' if np.isnan(r.warn_gap_m) else round(r.warn_gap_m)} |")
    (ROOT / "outputs" / "vanet_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=30.0, help="stop starting new runs after this many seconds; run again to resume")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        f = ROOT / "outputs" / "vanet_exp.csv"
        done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["exp", "label", "seed"])
        have = set(zip(done.exp, done.label, done.seed))
        todo = [j for j in jobs() if (j["exp"], j["label"], j["seed"]) not in have]
        t0, n = time.time(), 0
        with ProcessPoolExecutor(a.workers) as ex:
            for i in range(0, len(todo), a.workers):
                if time.time() - t0 > a.budget:
                    break
                rows = list(ex.map(run, todo[i:i + a.workers]))
                pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
                n += len(rows)
        print(f"ran {n}, remaining {len(todo) - n} of {len(jobs())}")
