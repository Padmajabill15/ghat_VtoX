"""Build the meeting dataset (counterfactual labels). SIMULATOR LABELS UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/make_dataset.py                       # 3 roads x 10 seeds x 1 h, v2v_rsu
python scripts/make_dataset.py --seeds 20 --rate 30
Writes data/datasets/meetings.csv. Column notes: data/datasets/README.md.

python scripts/make_dataset.py --road agumbe_v30 [--seeds 3] [--workers 4]
    One road folder in outputs/ (or a path). Appends each finished seed to data/datasets/<road>_meetings.csv, so a
    stop loses nothing; re-running skips seeds already in the file. pullouts.csv is chosen if the folder has none;
    no hairpins.csv means no roadside units.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # before numpy: several workers, one BLAS thread each

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ghat.dataset import ACTIONS, generate  # noqa: E402
from ghat.pullouts import choose_pullouts  # noqa: E402
from ghat.sim import SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402

ROADS = {"devimane": "outputs/devimane_to7.3km_v30", "agumbe": "outputs/agumbe_v30",
         "charmadi": "outputs/charmadi_probe_to13km_v30"}


def road_dir(road_id):
    """Known road id, folder name in outputs/, or a path."""
    if road_id in ROADS:
        return ROOT / ROADS[road_id]
    for d in (ROOT / "outputs" / road_id, Path(road_id)):
        if (d / "segments.csv").exists():
            return d
    raise FileNotFoundError(f"no road folder with segments.csv for '{road_id}' (looked in outputs/ and as a path)")


def job(args):
    road_id, seed, a = args
    d = road_dir(road_id)
    road = load_road(d, verbose=False)
    po = pd.read_csv(d / "pullouts.csv") if (d / "pullouts.csv").exists() else choose_pullouts(road)
    hp = pd.read_csv(d / "hairpins.csv") if (d / "hairpins.csv").exists() else pd.DataFrame(
        columns=["s_start_m", "s_end_m"])
    rsu = tuple(float(x) for x in (hp.s_start_m + hp.s_end_m) / 2)
    p = SimParams(mode="v2v_rsu", seed=seed, duration_s=a.duration, arrival_rate_vph=a.rate,
                  speed_kmh=30, rsu_s=rsu)
    return generate(road, po, p, road_id, meet_gap_m=a.meet_gap, horizon_s=a.horizon, max_meetings=a.cap)


def build_one_road(a):
    """--road mode: append finished seeds to <road>_meetings.csv as they complete."""
    rid = Path(a.road).name if Path(a.road).is_dir() else a.road
    road_dir(a.road)   # fail early with a clear message
    out = Path(a.out) if a.out else ROOT / "data" / "datasets" / f"{rid}_meetings.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out, usecols=["seed"]).seed) if out.exists() and out.stat().st_size else set()
    todo = [s for s in range(1, a.seeds + 1) if s not in done]
    print(f"{rid}: {len(done)} seeds already in {out.name}, running {len(todo)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, (a.road, s, a)): s for s in todo}
        for f in as_completed(futs):
            df = pd.DataFrame(f.result())
            if len(df):
                df["road"] = rid
                df.to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0, index=False)
            print(f"  seed {futs[f]}: {len(df)} meetings", flush=True)
    print(f"-> {out}  (simulator labels on assumed parameters)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roads", nargs="+", default=list(ROADS))
    ap.add_argument("--road", help="one road folder in outputs/ (or a path); appends to data/datasets/<road>_meetings.csv")
    ap.add_argument("--seeds", type=int, default=None, help="seeds 1..N per road (default 10; 3 with --road)")
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--rate", type=float, default=20.0, help="vehicles/h per direction")
    ap.add_argument("--meet-gap", type=float, default=300.0, help="meeting = decision with gap below this (m)")
    ap.add_argument("--horizon", type=float, default=900.0, help="max replay length per action (s)")
    ap.add_argument("--cap", type=int, default=5000, help="max meetings per road")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="default data/datasets/meetings.csv, or <road>_meetings.csv with --road")
    a = ap.parse_args()
    if a.seeds is None:
        a.seeds = 3 if a.road else 10
    if a.road:
        return build_one_road(a)
    a.out = a.out or str(ROOT / "data" / "datasets" / "meetings.csv")

    jobs = [(r, s, a) for r in a.roads for s in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [row for res in ex.map(job, jobs) for row in res]
    df = pd.DataFrame(rows)
    df = df.groupby("road", sort=False).head(a.cap).reset_index(drop=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"-> {out}  ({a.seeds} seeds x {a.duration / 60:g} min, {a.rate:g} veh/h each way; "
          "simulator labels on assumed parameters)")
    for r, g in df.groupby("road", sort=False):
        choice = g[g.n_actions >= 2]
        bal = choice.label.value_counts().reindex(ACTIONS, fill_value=0)
        ties = choice.best_actions.str.contains("|", regex=False).mean() if len(choice) else 0.0
        print(f"  {r}: {len(g)} meetings, {len(choice)} with >=2 actions; labels there: "
              + " ".join(f"{k}={v}" for k, v in bal.items()) + f"; tied-best {ties:.1%}")


if __name__ == "__main__":
    main()
