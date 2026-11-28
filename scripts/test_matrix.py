"""Test matrix: runs the simulator over many scenarios and checks invariants.

python scripts/test_matrix.py [--workers 4] [--quick]
Writes outputs/test_matrix.csv and prints a summary. Simulation under assumed parameters, not real traffic.
Checks (per run): no exception; collisions <= meetings; vehicles collided <= 2 x collisions; no radio warning in
no_warning/cautious; with min_warn_m = 200 every v2v warning comes at >= 150 m; the alert and warning builders run.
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

from ghat.alerts import alerts, driver_warnings, stats  # noqa: E402
from ghat.sim import MODES, Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402

PRESETS = {
    "Truck uphill meets car downhill": [("truck", "UP", 0), ("car", "DOWN", 0)],
    "Truck and bus, then a car": [("truck", "UP", 0), ("bus", "DOWN", 0), ("car", "DOWN", 120)],
    "Ambulance rushes downhill past a truck": [("truck", "UP", 0), ("ambulance", "DOWN", 60)],
    "Two-wheeler and bus": [("two_wheeler", "UP", 0), ("bus", "DOWN", 0)],
    "Busy morning (6 vehicles)": [("car", "UP", 0), ("truck", "UP", 90), ("bus", "UP", 200),
                                 ("car", "DOWN", 0), ("two_wheeler", "DOWN", 60), ("truck", "DOWN", 150)],
    "Convoy meets convoy (deadlock)": [("truck", "UP", 0), ("bus", "UP", 20), ("truck", "DOWN", 0), ("bus", "DOWN", 20)],
    "Ambulance stuck behind a queue": [("truck", "UP", 0), ("bus", "UP", 10), ("car", "DOWN", 0), ("ambulance", "DOWN", 40)],
    "Jammed queue meets an oncoming ambulance": [("truck", "UP", 0), ("bus", "UP", 8), ("car", "UP", 16), ("car", "UP", 24), ("ambulance", "DOWN", 60)],
    "Rush hour (8 vehicles, many deadlocks)": [("car", "UP", 0), ("truck", "UP", 40), ("bus", "UP", 80), ("car", "UP", 120),
                                               ("car", "DOWN", 0), ("truck", "DOWN", 30), ("bus", "DOWN", 70),
                                               ("truck", "DOWN", 110)],
}
ROADS = ["agumbe_v30", "devimane_to7.3km_v30", "charmadi_probe_to13km_v30"]
WEATHER = {"dry": {}, "rain": {"friction": 0.30}, "heavy rain": {"friction": 0.25},
           "fog 100 m": {"vis_cap_m": 100.0}, "heavy rain + fog": {"friction": 0.25, "vis_cap_m": 100.0}}


def jobs(quick):
    out = []
    scen = list(PRESETS) if not quick else list(PRESETS)[:3]
    for name in scen:                                     # A: every scenario x mode x who x min-warn
        for mode in MODES:
            for who in ("default", "rule2"):
                for mw in (0.0, 200.0):
                    out.append(dict(group="A scenarios", road=ROADS[0], scenario=name, mode=mode, who=who, mw=mw))
    for road in ROADS[1:]:                                # B: other roads
        for name in ("Ambulance rushes downhill past a truck", "Rush hour (8 vehicles, many deadlocks)"):
            for mode in MODES:
                out.append(dict(group="B roads", road=road, scenario=name, mode=mode, who="default", mw=200.0))
    for w in WEATHER:                                     # C: weather
        for name in ("Ambulance rushes downhill past a truck", "Busy morning (6 vehicles)"):
            for mw in (0.0, 200.0):
                out.append(dict(group="C weather", road=ROADS[0], scenario=name, mode="v2v_rsu", who="default", mw=mw,
                                weather=w))
    for rate in (5, 10, 20, 30) if not quick else (10,):  # D: random traffic
        for seed in (1, 2, 3):
            for mode in MODES:
                out.append(dict(group="D random", road=ROADS[0], scenario=f"random {rate}/h", mode=mode, who="default",
                                mw=200.0, rate=rate, seed=seed))
    return out


def run(j):
    t0 = time.time()
    try:
        d = ROOT / "outputs" / j["road"]
        road, po, hp = load_road(d, verbose=False), pd.read_csv(d / "pullouts.csv"), pd.read_csv(d / "hairpins.csv")
        rsu = tuple(round(float(v)) for v in (hp.s_start_m + hp.s_end_m) / 2)
        z = road.df["z_m"].to_numpy()
        up = 1 if z[-1] >= z[0] else -1
        sched = None
        if j["scenario"] in PRESETS:
            sched = [(float(s), up if dr == "UP" else -up, v) for v, dr, s in PRESETS[j["scenario"]]]
        p = SimParams(mode=j["mode"], priority=False, seed=j.get("seed", 1), duration_s=3600.0,
                      arrival_rate_vph=float(j.get("rate", 10)), rsu_s=rsu, who_yields=j["who"], min_warn_m=j["mw"],
                      **WEATHER[j.get("weather", "dry")])
        veh, meet, summ = Sim(road, po, p, schedule=sched).run()
        st, al, dw = stats(meet, veh), alerts(meet, veh), driver_warnings(meet, veh)
        problems = []
        if st["collisions"] > st["meetings"]:
            problems.append("collisions > meetings")
        if st["vehicles_collided"] > 2 * st["collisions"]:
            problems.append("vehicles collided > 2 x collisions")
        if st["collisions"] != summ["collisions"] or st["deadlocks"] != summ["deadlocks"]:
            problems.append("stats differ from simulator summary")
        if j["mode"] in ("no_warning", "cautious") and dw:
            problems.append("radio warning without radio")
        gaps = [w["gap_m"] for w in dw]
        if j["mw"] >= 200 and j["mode"].startswith("v2v") and gaps and min(gaps) < 150:
            problems.append(f"warning at only {min(gaps):.0f} m")
        return dict(j, vehicles=len(veh), done=summ["vehicles_done"], meetings=st["meetings"], collisions=st["collisions"],
                    near_misses=st["near_misses"], deadlocks=st["deadlocks"], deadlock_warnings=st["deadlock_warnings"],
                    warnings=len(dw), min_warn_gap=round(min(gaps)) if gaps else np.nan, alerts=len(al),
                    problems="; ".join(problems), secs=round(time.time() - t0, 1))
    except Exception as e:  # a crash is a failed check
        return dict(j, problems=f"EXCEPTION {type(e).__name__}: {str(e)[:120]}", secs=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", type=int, default=0, help="run slice N of --parts (for slow machines)")
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    js = jobs(a.quick)[a.part::a.parts]
    print(f"{len(js)} runs", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, js, chunksize=2))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / ("test_matrix.csv" if a.parts == 1 else f"test_matrix_part{a.part}.csv")
    df.to_csv(out, index=False)
    bad = df[df.problems.fillna("") != ""]
    print(df.groupby("group").agg(runs=("mode", "size"), collisions=("collisions", "sum"), deadlocks=("deadlocks", "sum")))
    print(f"problems: {len(bad)} of {len(df)}")
    for r in bad.itertuples():
        print("  ", r.group, r.road, r.scenario, r.mode, r.who, r.mw, "->", r.problems)
    print("->", out)
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
