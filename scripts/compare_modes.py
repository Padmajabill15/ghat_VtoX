"""Compare warning modes over several seeds. SIMULATION UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/compare_modes.py --speed 30 --rate 10 --seeds 1 2 3
RSUs default to the hairpin midpoints in <road>/hairpins.csv.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.pullouts import choose_pullouts  # noqa: E402
from ghat.sim import MODES, Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road, road_dir_for_speed  # noqa: E402

METRICS = [("collisions", "Collisions"), ("near_misses", "Near-misses"),
           ("deadlocks", "Deadlocks"), ("mean_wait_s", "Mean wait (s)")]


def one_run(args):
    d, to_km, po_path, cfg, method, seed, a = args
    road = load_road(d, to_km=to_km, verbose=False)
    po = pd.read_csv(po_path) if po_path else choose_pullouts(road)
    mode, prio = cfg.replace("+priority", ""), cfg.endswith("+priority") or method is not None
    p = SimParams(mode=mode, priority=prio, seed=seed, arrival_rate_vph=a.rate, duration_s=a.duration,
                  speed_kmh=a.speed or 30, rsu_s=tuple(a.rsu), who_yields="rule2" if method == "rule2" else "default",
                  min_warn_m=getattr(a, "min_warn", 0.0))
    _, _, s = Sim(road, po, p).run()
    return dict(seed=seed, **{**s, "mode": cfg})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--road-dir")
    g.add_argument("--speed", type=int, help="30 -> outputs/devimane_to7.3km_v30")
    ap.add_argument("--to-km", type=float)
    ap.add_argument("--rate", type=float, default=10.0, help="vehicles/h per direction")
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n-seeds", type=int, help="use seeds 1..N (overrides --seeds)")
    ap.add_argument("--configs", nargs="+", default=list(MODES) + ["v2v_rsu+priority"],
                    help="modes; add '+priority' to use priority.yaml rules")
    ap.add_argument("--method", choices=["priority", "rule2"],
                    help="who yields: priority.yaml or Rule v2, for every mode (priority.yaml also adds hold-at-entry "
                         "in both); default configs become the four modes")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--min-warn", type=float, default=0.0,
                    help="v2v modes: warn drivers at least this many metres apart (0 = off; an assumed design target)")
    ap.add_argument("--rsu", type=float, nargs="*", help="RSU positions (m); default: hairpin midpoints")
    a = ap.parse_args()
    if a.method and a.configs == ap.get_default("configs"):
        a.configs = list(MODES)
    if a.n_seeds:
        a.seeds = list(range(1, a.n_seeds + 1))

    d = Path(a.road_dir) if a.road_dir else road_dir_for_speed(a.speed)
    road = load_road(d, to_km=a.to_km)
    po = pd.read_csv(d / "pullouts.csv") if (d / "pullouts.csv").exists() else choose_pullouts(road)
    if a.rsu is None:
        hp = pd.read_csv(d / "hairpins.csv")
        a.rsu = [float(x) for x in (hp.s_start_m + hp.s_end_m) / 2]
    print(f"pull-outs: {len(po)}  RSUs at: {[round(x) for x in a.rsu]} m")

    po_path = d / "pullouts.csv" if (d / "pullouts.csv").exists() else None
    jobs = [(d, a.to_km, po_path, cfg, a.method, seed, a) for cfg in a.configs for seed in a.seeds]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one_run, jobs))
    else:
        rows = [one_run(j) for j in jobs]
    runs = pd.DataFrame(rows)
    cols = ["vehicles_done", "meetings"] + [m for m, _ in METRICS] + ["blind_meeting_share"]
    g = runs.groupby("mode", sort=False)[cols]
    mean, se = g.mean(), g.sem()
    summ = pd.concat({"mean": mean, "se": se}, axis=1).round(2)

    out = d / f"sim_compare_r{a.rate:g}" / (a.method or "")
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    summ.to_csv(out / "summary.csv")
    plot(runs, out / "compare_modes.png", a)
    print(pd.DataFrame({m: mean[m].map("{:.1f}".format) + " +/- " + se[m].map("{:.1f}".format)
                        for m, _ in METRICS}).to_string())
    print("Differences larger than the error bars (|diff| > SE_a + SE_b):")
    for m, _ in METRICS:
        for i, ma in enumerate(a.configs):
            for mb in a.configs[i + 1:]:
                if abs(mean.at[ma, m] - mean.at[mb, m]) > se.at[ma, m] + se.at[mb, m]:
                    print(f"  {m}: {ma} {mean.at[ma, m]:.1f} vs {mb} {mean.at[mb, m]:.1f}")
    print(f"-> {out}  ({len(a.seeds)} seeds; simulation under assumed parameters, not real traffic)")


def plot(runs, path, a):
    ink, muted, bar = "#0b0b0b", "#52514e", "#2a78d6"
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (m, title) in zip(axes, METRICS):
        g = runs.groupby("mode", sort=False)[m]
        mean, se = g.mean(), g.sem()
        x = range(len(mean))
        ax.bar(x, mean, width=0.6, color=bar, edgecolor="white", linewidth=2)
        ax.errorbar(x, mean, yerr=se, fmt="none", ecolor=ink, elinewidth=1.2, capsize=4)
        ax.set_xticks(list(x), [s.replace("_", "\n").replace("+", "\n+") for s in mean.index], fontsize=8, color=ink)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.tick_params(axis="y", labelsize=8, colors=muted)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"{len(a.seeds)} seeds, {a.rate:g} veh/h each way, {a.duration / 60:g} min per run "
                 f"(bars = mean, whiskers = +/-1 standard error). Simulation, assumed parameters.",
                 fontsize=9, color=muted, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
