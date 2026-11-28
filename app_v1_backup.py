"""Ghat-road V2X simulator: interactive page.

Run from the project folder (venv active):   streamlit run app.py

SIMULATION UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC. Road data (c) OpenStreetMap contributors (ODbL).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ghat.sim import MODES, VTYPES, Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402

MODE_TEXT = {
    "no_warning": "No warning: a driver knows about an oncoming vehicle only when it is within the visible distance.",
    "cautious": "Cautious drivers: no radio, but drivers slow down before blind bends.",
    "v2v_no_rsu": "V2V radio only: vehicles warn each other, but the hillside blocks the signal on blind stretches.",
    "v2v_rsu": "V2V + roadside units: units at the hairpins relay warnings around the blind bends.",
}
UP, DOWN = "Uphill (starts at the bottom)", "Downhill (starts at the top)"
LETTER = {"car": "C", "two_wheeler": "M", "truck": "T", "bus": "B", "ambulance": "A"}
COLOR = {"up": "#2a78d6", "down": "#c8501e"}
BLIND_RED = "#d03b3b"


# ---------------------------------------------------------------- data
def find_roads():
    out = {}
    for seg in sorted((ROOT / "outputs").glob("*/segments.csv")):
        d = seg.parent
        if d.name.startswith("sim_run") or not (d / "pullouts.csv").exists():
            continue
        if d.name.startswith("synthetic"):
            continue
        out[d.name] = d
    return out


@st.cache_data(show_spinner=False)
def load(folder):
    d = Path(folder)
    road = load_road(d, verbose=False)
    po = pd.read_csv(d / "pullouts.csv")
    hp = pd.read_csv(d / "hairpins.csv") if (d / "hairpins.csv").exists() else pd.DataFrame()
    return road, po, hp


def up_direction(road):
    z = road.df["z_m"].to_numpy()
    return 1 if z[-1] >= z[0] else -1


def xy_at(road, pos):
    p = np.clip(np.asarray(pos, float), road.s[0], road.s[-1])
    return np.interp(p, road.s, road.df["x"].to_numpy()), np.interp(p, road.s, road.df["y"].to_numpy())


# ---------------------------------------------------------------- simulation
def run_one(road, po, hp, mode, priority, rsu, schedule, duration, rate, seed, mix=None):
    p = SimParams(mode=mode, priority=priority, seed=seed, duration_s=float(duration),
                  arrival_rate_vph=float(rate), rsu_s=tuple(rsu))
    sim = Sim(road, po, p, schedule=schedule)
    veh, meet, summ = sim.run()
    return sim, veh, meet, summ


# ---------------------------------------------------------------- drawing
def draw_map(road, po, rsu, sim, veh, t, show_rsu):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x, y = road.df["x"].to_numpy(), road.df["y"].to_numpy()
    x0, y0 = x.min(), y.min()
    X, Y = (x - x0) / 1000, (y - y0) / 1000
    ax.plot(X, Y, color="#b9b8b2", lw=2.2, zorder=1)
    b = road.blind
    ax.scatter(X[b], Y[b], s=5, color=BLIND_RED, alpha=0.55, zorder=2, label="blind stretch")
    for r in po.itertuples():
        px, py = xy_at(road, (r.s_start_m + r.s_end_m) / 2)
        ax.scatter((px - x0) / 1000, (py - y0) / 1000, marker="s", s=48, color="#1b9e5a", zorder=3)
    ax.scatter([], [], marker="s", s=48, color="#1b9e5a", label="assumed pull-out")
    if show_rsu and len(rsu):
        for s in rsu:
            px, py = xy_at(road, s)
            ax.scatter((px - x0) / 1000, (py - y0) / 1000, marker="^", s=70, color="#6b3fa0", zorder=3)
        ax.scatter([], [], marker="^", s=70, color="#6b3fa0", label="roadside unit")
    tr = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
    if len(tr):
        tt = tr.t.iloc[(tr.t - t).abs().argmin()]
        now = tr[tr.t == tt]
        types = veh.set_index("vid").vtype.to_dict()
        for r in now.itertuples():
            px, py = xy_at(road, r.pos)
            c = COLOR["up"] if r.dir == sim.up_dir else COLOR["down"]
            ax.scatter((px - x0) / 1000, (py - y0) / 1000, s=150, color=c, edgecolor="white", linewidth=1.5, zorder=5)
            ax.text((px - x0) / 1000, (py - y0) / 1000, LETTER.get(types.get(r.vid, ""), "?"), color="white",
                    fontsize=7, ha="center", va="center", zorder=6, fontweight="bold")
    ax.scatter([], [], s=90, color=COLOR["up"], label="uphill vehicle")
    ax.scatter([], [], s=90, color=COLOR["down"], label="downhill vehicle")
    ax.set_aspect("equal")
    ax.set_xlabel("km east")
    ax.set_ylabel("km north")
    ax.legend(fontsize=7, loc="best", frameon=False, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def draw_time_space(road, po, sim, meet):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    tr = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
    for i in np.where(road.blind)[0]:
        ax.axhspan(road.s[i] / 1000, (road.s[i] + 5) / 1000, color="#eeeeec", lw=0)
    for vid, g in tr.groupby("vid"):
        c = COLOR["up"] if g.dir.iloc[0] == sim.up_dir else COLOR["down"]
        ax.plot(g.t / 60, g.pos / 1000, lw=1.4, color=c)
        ax.text(g.t.iloc[0] / 60, g.pos.iloc[0] / 1000, f" #{vid}", fontsize=7, color=c, va="bottom")
    for r in po.itertuples():
        ax.axhline((r.s_start_m + r.s_end_m) / 2000, color="#1b9e5a", lw=0.5, ls=":")
    if len(meet):
        nm, co = meet[meet.near_miss & ~meet.collision], meet[meet.collision]
        ax.scatter(nm.t / 60, nm.s_m / 1000, s=35, color="#e08a00", zorder=3, label="near-miss")
        ax.scatter(co.t / 60, co.s_m / 1000, s=50, marker="x", color=BLIND_RED, zorder=4, label="collision")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("position along road (km)")
    ax.set_title("Each line is a vehicle. Grey bands are blind stretches; dotted lines are pull-outs.",
                 fontsize=8, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def meeting_text(m, veh):
    types = veh.set_index("vid")
    ups = veh.set_index("vid").uphill.to_dict()

    def name(v):
        return f"{types.vtype[v].replace('_', ' ')} #{v} ({'uphill' if ups[v] else 'downhill'})"

    where = "in a blind stretch" if m.blind else "where the road is visible"
    out = ("collision" if m.collision else "near-miss" if m.near_miss else "passed safely")
    yl = f"{name(int(m.yielder))} yields" if pd.notna(m.yielder) and m.yielder >= 0 else "no yield was needed"
    if getattr(m, "squeeze", False):
        yl = "the two-wheeler squeezes past"
    dl = " Deadlock: nobody could move, cleared by creeping past." if m.deadlock else ""
    return (f"{m.t:.0f} s, km {m.s_m / 1000:.2f}: {name(int(m.a))} and {name(int(m.b))} meet {where} "
            f"(gap {m.gap_m:.0f} m). {yl}. Result: {out}.{dl}")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Ghat road V2X simulator", layout="wide")
st.title("Ghat road V2X simulator")
st.warning("Simulation under assumed parameters, not real traffic. Road data © OpenStreetMap contributors (ODbL). "
           "Pull-out locations, vehicle behaviour and priority rules are assumptions.")

roads = find_roads()
if not roads:
    st.error("No roads found in outputs/. Run scripts/fetch_road.py, scripts/detect_blindspots.py and "
             "python -m ghat.pullouts first.")
    st.stop()

with st.sidebar:
    st.header("Setup")
    name = st.selectbox("Road", list(roads))
    road, po, hp = load(str(roads[name]))
    mode = st.selectbox("Warning system", MODES, index=3)
    st.caption(MODE_TEXT[mode])
    priority = st.checkbox("Use the priority rules (priority.yaml)", value=False,
                           help="Rules are marked unverified against IRC:SP:48.")
    default_rsu = [round(float(v)) for v in (hp.s_start_m + hp.s_end_m) / 2] if len(hp) else []
    rsu_txt = st.text_input("Roadside units (metres along road)", ", ".join(map(str, default_rsu)),
                            disabled=mode != "v2v_rsu")
    try:
        rsu = [float(v) for v in rsu_txt.replace(";", ",").split(",") if v.strip()]
    except ValueError:
        st.error("Roadside units: numbers separated by commas.")
        rsu = default_rsu
    scenario = st.radio("Traffic", ["My vehicles", "Random traffic"])
    duration = st.number_input("Duration (s)", 300, 7200, 1800, 300)
    seed = st.number_input("Random seed", 1, 9999, 1)
    rate = st.slider("Vehicles/hour each way (random traffic)", 2, 30, 10) if scenario == "Random traffic" else 0

st.caption(f"{name}: {road.length / 1000:.1f} km, {len(hp)} hairpins, {len(po)} assumed pull-outs, "
           f"{100 * road.blind.mean():.0f}% of the road blind at 30 km/h (assumed hillside distance 3 m).")

schedule = None
if scenario == "My vehicles":
    st.subheader("1. Choose your vehicles")
    st.write("Add rows: type, where it starts, and when it enters the road. A vehicle that starts at the bottom "
             "climbs; one that starts at the top descends.")
    default = pd.DataFrame({"vehicle": ["truck", "bus", "car"], "direction": [UP, DOWN, DOWN], "start (s)": [0, 0, 120]})
    edited = st.data_editor(
        default, num_rows="dynamic", width="stretch", key="veh_table",
        column_config={
            "vehicle": st.column_config.SelectboxColumn(options=list(VTYPES), required=True),
            "direction": st.column_config.SelectboxColumn(options=[UP, DOWN], required=True),
            "start (s)": st.column_config.NumberColumn(min_value=0, max_value=int(duration), step=10, required=True),
        })
    ud = up_direction(road)
    rows = edited.dropna()
    schedule = [(float(r["start (s)"]), ud if r.direction == UP else -ud, r.vehicle) for _, r in rows.iterrows()]
    if not schedule:
        st.info("Add at least one vehicle.")

st.subheader("2. Run")
c1, c2 = st.columns([1, 1])
go = c1.button("Run simulation", type="primary", disabled=scenario == "My vehicles" and not schedule)
cmp_all = c2.button("Compare all 4 warning systems")

if go or cmp_all:
    with st.spinner("Simulating..."):
        if go:
            sim, veh, meet, summ = run_one(road, po, hp, mode, priority, rsu, schedule, duration, rate, seed)
            st.session_state["res"] = dict(sim=sim, veh=veh, meet=meet, summ=summ, road=name, mode=mode)
            st.session_state.pop("cmp", None)
        else:
            rows_ = []
            for m_ in MODES:
                _, _, _, s_ = run_one(road, po, hp, m_, priority, rsu, schedule, duration, rate, seed)
                rows_.append(s_)
            st.session_state["cmp"] = pd.DataFrame(rows_)

if "cmp" in st.session_state:
    st.subheader("Comparison of the four warning systems (same vehicles, same seed)")
    st.dataframe(st.session_state["cmp"], width="stretch", hide_index=True)
    if scenario == "Random traffic":
        st.caption("One seed is one random sample; differences between modes can be noise. Use scripts/compare_modes.py "
                   "with many seeds for conclusions.")

res = st.session_state.get("res")
if res and res["road"] == name:
    sim, veh, meet, summ = res["sim"], res["veh"], res["meet"], res["summ"]
    st.subheader(f"3. Result: {res['mode']}")
    k = st.columns(6)
    k[0].metric("Vehicles finished", summ["vehicles_done"])
    k[1].metric("Meetings", summ["meetings"])
    k[2].metric("Near-misses", summ["near_misses"])
    k[3].metric("Collisions", summ["collisions"])
    k[4].metric("Deadlocks", summ["deadlocks"])
    k[5].metric("Mean wait (s)", summ["mean_wait_s"])

    st.markdown("**Watch it play.** Drag the slider to move through time. "
                "Letters: C car, M two-wheeler, T truck, B bus, A ambulance.")
    t = st.slider("Time (s)", 0, int(duration), 0, step=5, key="t_slider")
    st.pyplot(draw_map(road, po, rsu, sim, veh, t, res["mode"] == "v2v_rsu"))

    st.markdown("**What happened (plain language)**")
    if len(meet):
        shown = meet.sort_values("t")
        for m in shown.itertuples():
            st.write("• " + meeting_text(m, veh))
    else:
        st.write("No two vehicles met on the road in this run.")
    st.caption("These sentences come from fixed templates over the simulator log. A language-model explanation of "
               "each decision is a later step of the project.")

    with st.expander("Time-space diagram"):
        st.pyplot(draw_time_space(road, po, sim, meet))
    with st.expander("Vehicle table"):
        st.dataframe(veh, width="stretch", hide_index=True)
