"""One simulation run. SIMULATION UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC.

python scripts/run_sim.py --speed 30 --mode v2v_rsu --duration 3600 --seed 1 --arrival-rate 10
Writes summary.csv (metrics), vehicles.csv, meetings.csv and time_space.png into
<road>/sim_run_<mode>_s<seed>/.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ghat.pullouts import choose_pullouts  # noqa: E402
from ghat.sim import MODES, Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road, road_dir_for_speed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--road", help="road folder (default: outputs/devimane_to7.3km_v<speed>)")
    ap.add_argument("--to-km", type=float)
    ap.add_argument("--speed", type=int, default=30, help="speed limit km/h (also picks the road folder)")
    ap.add_argument("--duration", type=float, default=3600.0, help="seconds")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arrival-rate", type=float, default=10.0, help="vehicles/h per direction")
    ap.add_argument("--mode", choices=MODES, default="no_warning")
    ap.add_argument("--priority", action="store_true", help="use priority.yaml rules")
    ap.add_argument("--rsu", type=float, nargs="*", help="RSU positions (m); default: hairpin midpoints")
    a = ap.parse_args()

    d = Path(a.road) if a.road else road_dir_for_speed(a.speed)
    road = load_road(d, to_km=a.to_km)
    po = pd.read_csv(d / "pullouts.csv") if (d / "pullouts.csv").exists() else choose_pullouts(road)
    if a.rsu is None:
        hp = pd.read_csv(d / "hairpins.csv") if (d / "hairpins.csv").exists() else None
        a.rsu = [] if hp is None else [float(x) for x in (hp.s_start_m + hp.s_end_m) / 2]
    p = SimParams(mode=a.mode, priority=a.priority, seed=a.seed, duration_s=a.duration,
                  arrival_rate_vph=a.arrival_rate, speed_kmh=a.speed, rsu_s=tuple(a.rsu))
    sim = Sim(road, po, p)
    veh, meet, s = sim.run()

    out = d / f"sim_run_{sim.mode}_s{a.seed}"
    out.mkdir(exist_ok=True)
    pd.DataFrame([s]).to_csv(out / "summary.csv", index=False)
    veh.to_csv(out / "vehicles.csv", index=False)
    meet.to_csv(out / "meetings.csv", index=False)
    plot(sim, meet, out / "time_space.png")
    print(s)
    print(f"-> {out}  (simulation under assumed parameters, not real traffic)")


def plot(sim, meet, path):
    """Time-space diagram: each line is a vehicle; red = collision, orange = near-miss."""
    tr = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
    fig, ax = plt.subplots(figsize=(10, 5))
    blind = sim.road.blind
    for i in range(len(blind)):
        if blind[i]:
            ax.axhspan(sim.road.s[i] / 1000, (sim.road.s[i] + 5) / 1000, color="#eeeeec", lw=0)
    for vid, g in tr.groupby("vid"):
        ax.plot(g.t / 60, g.pos / 1000, lw=0.9, color="#2a78d6" if g.dir.iloc[0] == sim.up_dir else "#52514e")
    for po in sim.po:
        if not po["end"]:
            ax.axhline(po["a"] / 1000, color="#1b9e5a", lw=0.6, ls=":")
    if len(meet):
        nm = meet[meet.near_miss & ~meet.collision]
        co = meet[meet.collision]
        ax.scatter(nm.t / 60, nm.s_m / 1000, s=25, color="#e08a00", zorder=3, label="near-miss")
        ax.scatter(co.t / 60, co.s_m / 1000, s=40, marker="x", color="#d03b3b", zorder=4, label="collision")
    ax.plot([], [], color="#2a78d6", label="uphill")
    ax.plot([], [], color="#52514e", label="downhill")
    ax.plot([], [], color="#1b9e5a", ls=":", label="assumed pull-out")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("position along road (km)")
    ax.set_title(f"{sim.mode}, seed {sim.p.seed}: grey bands = blind stretches. Simulation, assumed parameters.",
                 fontsize=9, loc="left")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
