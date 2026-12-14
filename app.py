"""Ghat-road V2X simulator: interactive page.

Run from the project folder (venv active):   streamlit run app.py

SIMULATION UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC. Road data (c) OpenStreetMap contributors (ODbL).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re
import streamlit as st
import streamlit.components.v1 as components


def show_html(page, height):
    """Show an HTML page: st.iframe on new Streamlit, components.html on old."""
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:
        components.html(page, height=height, scrolling=True)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ghat import anim as cartoon  # noqa: E402  (cartoon view, optional)
from ghat import fuel as fuelmod, pois as poimod  # noqa: E402  (fuel + nearby places, optional)
from ghat import cot_plus as cotp  # noqa: E402  (more chain of thought, optional)
from ghat import conditions as condmod, prevent as prevmod, voice as voicemod  # noqa: E402  (surface/safe speed, prevention, voice; optional)
from ghat.pullouts import irc_pullouts  # noqa: E402
from ghat.sim import MODES, VTYPES, Sim, SimParams  # noqa: E402
from ghat.alerts import _name as veh_name, alerts as make_alerts, driver_warnings, stats as make_stats  # noqa: E402
from ghat.dataset import DatasetSim, features  # noqa: E402
from ghat.cot import cot_decide, trust_chain  # noqa: E402  (chain of thought, optional)
from ghat.explain import ollama_llm, paraphrase, decide, explain, trust_check, validate  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from ghat.weather import fetch_weather, weather_to_params  # noqa: E402
from ghat.discover import discover  # noqa: E402
from ghat.suggest import nearby_ghats, parse_center  # noqa: E402

MODE_TEXT = {
    "no_warning": "No warning: a driver knows about an oncoming vehicle only when it is within the visible distance.",
    "cautious": "Cautious drivers: no radio, but drivers slow down before blind bends.",
    "v2v_no_rsu": "V2V radio only: vehicles warn each other, but the hillside blocks the signal on blind stretches.",
    "v2v_rsu": "V2V + roadside units: units at the hairpins relay warnings around the blind bends.",
}
UP, DOWN = "Uphill (starts at the bottom)", "Downhill (starts at the top)"
LETTER = {"car": "C", "two_wheeler": "M", "truck": "T", "bus": "B", "ambulance": "A"}
COLOR = {"up": "#2a78d6", "down": "#c8501e"}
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
    "Long jam -> diversion (44 vehicles)": [("truck", "UP", 0), ("bus", "UP", 20), ("truck", "DOWN", 0), ("bus", "DOWN", 20)]
                                           + [(["car", "car", "truck", "bus"][i % 4], "UP" if i % 2 else "DOWN", 300 + 30 * i)
                                              for i in range(40)],
    "Ambulance at the back of a long queue (extreme)": [(["truck", "bus"][i % 2], "DOWN", 8 * i) for i in range(5)]
                                                       + [(["car", "truck", "bus"][i % 3], "UP", 60 + i) for i in range(10)]
                                                       + [("ambulance", "UP", 75)],
    "Start empty (build your own)": [("car", "UP", 0)],
}
PRESET_NOTES = {
    "Truck uphill meets car downhill": "Basic meeting: one heavy and one light vehicle, who yields?",
    "Truck and bus, then a car": "Two heavy vehicles meet, then a third arrives behind.",
    "Ambulance at the back of a long queue (extreme)": "An ambulance arrives behind 10 vehicles while 5 heavy vehicles come down. "
        "Tick '🚑 Ambulance priority' (sidebar: Road surface ... voice) and compare: it moves to the front, vehicles ahead pull in, "
        "oncoming ones wait. Use Duration 4800 s.",
    "Ambulance rushes downhill past a truck": "Emergency vehicle gets priority.",
    "Two-wheeler and bus": "A two-wheeler squeezes past instead of waiting.",
    "Busy morning (6 vehicles)": "Mixed traffic: collisions, close calls and deadlocks can all appear.",
    "Convoy meets convoy (deadlock)": "Two heavy convoys meet head-on: expect deadlock warnings.",
    "Ambulance stuck behind a queue": "Does the emergency vehicle get through, and does the queue lock up?",
    "Jammed queue meets an oncoming ambulance": "A bunched-up queue climbs; the vehicles behind the first one are warned by relay, earlier than the head.",
    "Rush hour (8 vehicles, many deadlocks)": "Dense traffic: many stand-offs; look at the deadlock warnings and statistics.",
    "Long jam -> diversion (44 vehicles)": "Two convoys lock up mid-road while 40 more vehicles keep arriving. Once the jam "
                                           "is longer than the jam limit (sidebar, default 2 km), new arrivals are told to "
                                           "take the other route before entering. Use Duration 2400 s or more.",
    "Start empty (build your own)": "Add your own vehicles in the table.",
}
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


def build_road(name, place, start, end, ref, dist, speed=30):
    """Download + analyse a new road using the same scripts as the command line. Slow, needs internet."""
    py = sys.executable
    fetch = [py, "scripts/fetch_road.py", "--name", name, "--dist", str(dist)]
    if start and end:
        fetch += ["--start", start, "--end", end]
    else:
        fetch += ["--place", place]
        if ref:
            fetch += ["--ref", ref]
    steps = [("Downloading the road and elevation", fetch),
             ("Finding blind spots", [py, "scripts/detect_blindspots.py", "--road", name, "--speed", str(speed)]),
             ("Choosing assumed pull-outs", [py, "-m", "ghat.pullouts", "--road-dir", f"outputs/{name}_v{speed}"])]
    for label, cmd in steps:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            err = (r.stderr or r.stdout)
            if "Give --ref" in err:
                return False, "Type the road reference (for example NH 75) or use 'Two points'."
            if "Nominatim" in err:
                return False, ("The place was not found. Try the name of a village or town near the road "
                               "(for example 'Shiradi, Karnataka'), or use 'Two points' with start and end lat,lon.")
            return False, f"{label} failed:\n" + err[-800:]
    return True, "done"


def up_direction(road):
    z = road.df["z_m"].to_numpy()
    return 1 if z[-1] >= z[0] else -1


def xy_at(road, pos):
    p = np.clip(np.asarray(pos, float), road.s[0], road.s[-1])
    return np.interp(p, road.s, road.df["x"].to_numpy()), np.interp(p, road.s, road.df["y"].to_numpy())


# ---------------------------------------------------------------- simulation
def run_one(road, po, hp, mode, priority, rsu, schedule, duration, rate, seed, mix=None, who="default", wx=None,
            fuel_start=None, pois=None, low_km=20.0):
    p = SimParams(mode=mode, priority=priority, seed=seed, duration_s=float(duration),
                  arrival_rate_vph=float(rate), rsu_s=tuple(rsu), who_yields=who, **(wx or {}))
    sim = Sim(road, po, p, schedule=schedule)
    try:
        cartoon.attach(sim)          # cartoon view: records positions once a second; results are unchanged
    except Exception:
        pass
    try:
        fuelmod.attach(sim, fuel_start, pois, low_km=low_km)   # fuel + nearby places: notices only, results unchanged
    except Exception:
        pass
    try:
        cotp.attach_entry(sim)       # "should I enter now?" advice for every arriving vehicle; results unchanged
    except Exception:
        pass
    veh, meet, summ = sim.run()
    return sim, veh, meet, summ


# ---------------------------------------------------------------- drawing
def build_base(road, po, rsu, show_rsu):
    """Static part of the map (road, blind stretches, pull-outs, roadside units). Drawn once, reused per frame."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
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
        for s_ in rsu:
            px, py = xy_at(road, s_)
            ax.scatter((px - x0) / 1000, (py - y0) / 1000, marker="^", s=70, color="#6b3fa0", zorder=3)
        ax.scatter([], [], marker="^", s=70, color="#6b3fa0", label="roadside unit")
    ax.scatter([], [], s=90, color=COLOR["up"], label="uphill vehicle")
    ax.scatter([], [], s=90, color=COLOR["down"], label="downhill vehicle")
    ax.set_aspect("equal")
    ax.set_xlabel("km east")
    ax.set_ylabel("km north")
    ax.legend(fontsize=7, loc="best", frameon=False, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig, ax, x0, y0


def add_vehicles(ax, x0, y0, road, sim, veh, t):
    """Draw the vehicles at time t; returns the artists so they can be removed for the next frame."""
    arts = []
    tr = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
    if len(tr):
        tt = tr.t.iloc[(tr.t - t).abs().argmin()]
        now = tr[tr.t == tt]
        types = veh.set_index("vid").vtype.to_dict()
        for r in now.itertuples():
            px, py = xy_at(road, r.pos)
            c = COLOR["up"] if r.dir == sim.up_dir else COLOR["down"]
            arts.append(ax.scatter((px - x0) / 1000, (py - y0) / 1000, s=330, color=c, edgecolor="white",
                                   linewidth=2, zorder=5))
            arts.append(ax.text((px - x0) / 1000, (py - y0) / 1000, LETTER.get(types.get(r.vid, ""), "?") + str(r.vid),
                                color="white", fontsize=8, ha="center", va="center", zorder=6, fontweight="bold"))
    return arts


def draw_map(road, po, rsu, sim, veh, t, show_rsu):
    fig, ax, x0, y0 = build_base(road, po, rsu, show_rsu)
    add_vehicles(ax, x0, y0, road, sim, veh, t)
    return fig


def base_image(road, po, rsu, show_rsu, dpi=100):
    """Render the static map once to a picture; return it with a function mapping (x_km, y_km) to pixels."""
    import io
    from PIL import Image
    fig, ax, x0, y0 = build_base(road, po, rsu, show_rsu)
    fig.set_dpi(dpi)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    img = Image.open(buf).convert("RGB")
    H = img.height
    tr = ax.transData

    def to_px(xkm, ykm):
        px, py = tr.transform((xkm, ykm))
        return float(px), H - float(py)

    plt.close(fig)
    return img, to_px, x0, y0


def fast_frame(base, to_px, x0, y0, road, sim, veh, t, font):
    """Copy of the base picture with the vehicles drawn at time t (about a millisecond)."""
    from PIL import ImageDraw
    img = base.copy()
    d = ImageDraw.Draw(img)
    tr = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
    if len(tr):
        tt = tr.t.iloc[(tr.t - t).abs().argmin()]
        types = veh.set_index("vid").vtype.to_dict()
        for r in tr[tr.t == tt].itertuples():
            px, py = xy_at(road, r.pos)
            cx, cy = to_px((px - x0) / 1000, (py - y0) / 1000)
            c = COLOR["up"] if r.dir == sim.up_dir else COLOR["down"]
            d.ellipse([cx - 15, cy - 15, cx + 15, cy + 15], fill=c, outline="white", width=2)
            d.text((cx, cy), LETTER.get(types.get(r.vid, ""), "?") + str(r.vid), fill="white", font=font, anchor="mm")
    return img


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
st.caption("What happens when two vehicles meet on a single-lane ghat road, with and without warnings.")
st.warning("Simulation under assumed parameters, not real traffic. Road data © OpenStreetMap contributors (ODbL). "
           "Pull-out locations, vehicle behaviour and priority rules are assumptions.")

roads = find_roads()
if not roads:
    st.error("No roads found in outputs/. Run scripts/fetch_road.py, scripts/detect_blindspots.py and "
             "python -m ghat.pullouts first, or add one in the sidebar.")
    st.stop()

with st.sidebar:
    st.header("Setup")
    name = st.selectbox("Road", list(roads))
    road, po, hp = load(str(roads[name]))
    irc = st.checkbox("What if the road met IRC:52 (more passing places)", key="irc",
                      help="Adds an ASSUMED passing place at every hairpin (an IRC hairpin is widened) and more passing "
                           "places so there are at least 2 per km. Sight distance is not changed.")
    if irc:
        n0_ = len(po)
        po = irc_pullouts(road, po, hp)
        st.caption(f"Passing places: {n0_} -> {len(po)} ({n0_ / road.length * 1000:.1f} -> "
                   f"{len(po) / road.length * 1000:.1f} per km).")
    mode = st.selectbox("Warning system", MODES, index=3)
    st.caption(MODE_TEXT[mode])
    priority = st.checkbox("Use the priority rules (priority.yaml)", value=False,
                           help="Rules are marked unverified against IRC:SP:48.")
    who = st.radio("Who yields", ["priority.yaml (current)", "Rule v2"], key="who_yields",
                   help="Rule v2: ambulance first, else the downhill vehicle yields, using the pull-out behind if "
                        "possible (ghat/explain.py). Unverified vs IRC:SP:48.")
    who = "rule2" if who == "Rule v2" else "default"
    default_rsu = [round(float(v)) for v in (hp.s_start_m + hp.s_end_m) / 2] if len(hp) else []
    rsu_txt = st.text_input("Roadside units (metres along road)", ", ".join(map(str, default_rsu)),
                            disabled=mode != "v2v_rsu")
    try:
        rsu = [float(v) for v in rsu_txt.replace(";", ",").split(",") if v.strip()]
    except ValueError:
        st.error("Roadside units: numbers separated by commas.")
        rsu = default_rsu
    scenario = st.radio("Traffic", ["My vehicles", "Random traffic"])
    duration = st.number_input("Duration (s)", 300, 7200, 3600, 300,
                               help="Long roads need longer: a vehicle must reach the far end to count as finished.")
    seed = st.number_input("Random seed", 1, 9999, 1)
    use_wx = st.checkbox("Use current weather (needs internet)", key="use_wx",
                         help="Reads rain and visibility for this road from the free Open-Meteo service. Rain lowers "
                              "braking grip and fog shortens sight in the simulation. The numbers are assumptions.")
    wx = None
    min_warn = st.slider("Minimum warning distance (m)", 0, 400, 200, step=50, key="min_warn",
                         help="V2V modes only. Drivers get the warning at least this far apart. 0 = off (warning only when radio or roadside units reach them). A design target, not a measurement.")
    with st.expander("Radio realism (V2V modes)"):
        st.caption("All 0 = a perfect radio. Assumptions to test how fragile the warnings are.")
        p_loss = st.slider("Chance a radio message is lost (%)", 0, 80, 0, step=10, key="p_loss") / 100
        delay_s = st.slider("Radio delay (s)", 0.0, 5.0, 0.0, step=0.5, key="delay_s")
        hop_s = st.slider("Extra delay per relay hop (s)", 0.0, 3.0, 0.0, step=0.5, key="hop_s")
        blind_tol = st.select_slider("Radio can pass this much blind road (m)", [0, 50, 100, 200], value=0, key="blind_tol",
                                     help="0 = any blind stretch between two vehicles blocks the direct radio link (strict).")
    if use_wx:
        if st.session_state.get("wx_road") != name or st.button("Refresh weather"):
            try:
                lat_c, lon_c = float(road.df["lat"].mean()), float(road.df["lon"].mean())
                with st.spinner("Asking Open-Meteo..."):
                    st.session_state["wx_data"] = fetch_weather(lat_c, lon_c)
                st.session_state["wx_err"] = None
            except Exception as e_:  # no internet, no lat/lon columns, or a bad answer
                st.session_state["wx_data"], st.session_state["wx_err"] = None, str(e_)[:200]
            st.session_state["wx_road"] = name
        fr_, cap_, wx_txt = weather_to_params(st.session_state.get("wx_data"))
        wx = {"friction": fr_, "vis_cap_m": cap_}
        if st.session_state.get("wx_err"):
            st.warning(st.session_state["wx_err"])
        st.caption("Weather used: " + wx_txt + ". It changes braking and sight in the simulation, "
                   "not the blind-spot map or the dataset.")
    wx = dict(wx or {}, min_warn_m=float(min_warn), queue_gap_m=200.0 if min_warn else 0.0, p_loss=float(p_loss),
              delay_s=float(delay_s), hop_delay_s=float(hop_s), radio_blind_tol_m=float(blind_tol))
    with st.expander("Jam limit and diversion"):
        jam_km = st.slider("Divert vehicles when the jam is longer than (km)", 0.5, 5.0, 2.0, step=0.5, key="jam_km",
                           help="Vehicles that would wait further back than this behind a stand-off are told to take "
                                "the other route before entering.")
        detour_min = st.slider("The other route takes this much longer (min)", 0, 60, 15, step=5, key="detour_min",
                               help="ASSUMED. Added to a diverted vehicle's wait, so a diversion is not free.")
    wx = dict(wx, jam_limit_m=jam_km * 1000.0, detour_s=detour_min * 60.0)
    # >>> road surface, safer driving, deadlock prevention, routing, voice (optional add-on; remove with ghat/conditions.py,
    #     ghat/prevent.py, ghat/voice.py). All options default to off, so the results are unchanged unless ticked.
    with st.expander("Road surface, weather speed, deadlock prevention, routing, voice"):
        sfile = Path(roads[name]) / "surface.csv"
        s_default = ", ".join(f"{k} {a:.0f}-{b:.0f}" for a, b, k in condmod.load_surface(roads[name]))
        s_txt = st.text_input("Rough road stretches (metres along the road)", value=s_default, key=f"surf_{name}",
                              help="For example: gravel 2000-2600, potholes 4100-4300. Kinds: " + ", ".join(condmod.SURFACE)
                                   + ". Grip and speed limits per kind are ASSUMED.")
        try:
            surface = condmod.parse_stretches(s_txt)
        except ValueError as e_:
            st.error(str(e_))
            surface = ()
        st.caption(("From OpenStreetMap (surface.csv)." if sfile.exists() else "No surface.csv for this road: "
                    "everything not listed is asphalt (assumed).") + " Rain and fog lower the grip further.")
        if st.button("Fetch surface from OpenStreetMap (needs internet)", key="surf_go"):
            try:
                with st.spinner("Asking OpenStreetMap..."):
                    sdf = condmod.fetch_surface(road.df)
                sdf.to_csv(sfile, index=False)
                st.success(f"{len(sdf)} non-asphalt stretches saved. Reloading.")
                st.session_state.pop(f"surf_{name}", None)
                st.rerun()
            except Exception as e_:
                st.warning(f"Could not fetch ({str(e_)[:120]}). Type the stretches instead.")
        safe_on = st.checkbox("Drive to the conditions (always able to stop within sight)", key="safe_on",
                              help="Every driver slows to the speed at which the stopping distance (weather + surface) "
                                   "fits in the distance they can see.")
        look_on = st.checkbox("Look-ahead at pull-outs (wait before a one-lane stretch with oncoming traffic)",
                              key="look_on")
        turns_on = st.checkbox("Fair one-way turns at the entrances (enter only when no oncoming vehicle is on the road)",
                               key="turns_on", help="Stops deadlocks at the entrance, where a queue has room. The other end "
                                                    "gets its turn after its first vehicle has waited 2 minutes.")
        route_on = st.checkbox("Route-aware diversion (take the other route when it is expected to be faster)",
                               key="route_on")
        car_free = float(np.sum(5.0 / np.maximum(Sim(road, po, SimParams())._profile("car", up_direction(road)), 0.5)))
        alt_default = pd.DataFrame([dict(name="Other route (assumed)", length_km=round((car_free + detour_min * 60) / 3600 * 40, 1),
                                         speed_kmh=40.0)])
        routes_df = st.data_editor(alt_default, num_rows="dynamic", key=f"routes_{name}", hide_index=True,
                                   column_config={"length_km": st.column_config.NumberColumn(min_value=0.5, step=0.5),
                                                  "speed_kmh": st.column_config.NumberColumn(min_value=5, step=5)})
        routes = [r for r in routes_df.dropna().to_dict("records") if r["length_km"] and r["speed_kmh"]]
        alt_s = min((r["length_km"] / r["speed_kmh"] * 3600 for r in routes), default=None)
        st.caption(f"This ghat takes a car about {car_free / 60:.0f} min with no waiting. Other routes are ASSUMED unless "
                   "you type real lengths and average speeds.")
        amb_on = st.checkbox("🚑 Ambulance priority (front of the queue, vehicles ahead pull in, oncoming wait)", key="amb_on",
                             help="An ambulance anywhere in a queue goes first: it moves to the front of the entrance queue, "
                                  "vehicles ahead of it pull into their next pull-out, oncoming vehicles wait in a pull-out, and "
                                  "the far entrance holds new vehicles. Vehicles within 800 m are told (ASSUMED siren V2X range).")
        voice_on = st.checkbox("🔊 Voice alerts (browser voice, offline in Chrome / Edge)", key="voice_on")
        voice_lang = st.selectbox("Voice", ["en-IN", "en-GB", "en-US"], key="voice_lang") if voice_on else "en-IN"
    wx = dict(wx, surface=surface, safe_speed=safe_on, lookahead=look_on, entry_turns=turns_on, route_aware=route_on,
              alt_route_s=alt_s, ambulance_priority=amb_on)
    # <<< road surface ...
    with st.expander("Fuel and nearby places"):
        low_km = st.slider("Warn when the fuel left is enough for less than (km)", 5, 50, 20, step=5, key="low_km")
        st.caption("Fuel economy, tank size and idling use are assumed per vehicle type; climbing uses more, "
                   "descending less. Leave 'fuel (%)' empty in the vehicle table for a random level.")
        pois_df = poimod.load(roads[name])
        st.caption(f"Nearby places saved for this road: {int((pois_df.category == 'fuel').sum())} fuel stations, "
                   f"{int((pois_df.category == 'tourist').sum())} tourist places." if len(pois_df) else
                   "No nearby places saved for this road yet.")
        prad = st.slider("Search distance from the road (km)", 1, 15, 5, key="poi_km")
        if st.button("Find fuel stations and tourist places (needs internet)", key="poi_go"):
            try:
                with st.spinner("Asking OpenStreetMap..."):
                    pois_df = poimod.fetch(road.df, prad * 1000.0)
                poimod.save(pois_df, roads[name])
                st.success(f"Saved {len(pois_df)} places. Place data (c) OpenStreetMap contributors.")
            except Exception as e_:
                st.error(f"Could not reach OpenStreetMap: {str(e_)[:150]}")
    rate = st.slider("Vehicles/hour each way (random traffic)", 2, 30, 10) if scenario == "Random traffic" else 0

    with st.expander("Add a new road (slow, needs internet)"):
        st.caption("Uses the same free OpenStreetMap + elevation sources as the scripts. Takes several minutes and "
                   "uses a lot of CPU, so avoid it while a long job is running. Check the result on openstreetmap.org.")
        _geo = components.declare_component("ghat_geo", path=str(ROOT / "ghat" / "geo"))
        loc = _geo(key="geo_btn", default=None)
        if loc and not loc.get("error"):
            new = (round(loc["lat"], 5), round(loc["lon"], 5))
            if st.session_state.get("my_loc") != new:
                st.session_state["my_loc"] = new
                st.session_state["nr_near"] = f"{new[0]}, {new[1]}"
        elif loc:
            st.caption(f"Location not available ({loc['error']}). Type a place or lat,lon below instead.")
        if st.session_state.get("my_loc"):
            st.caption("Your location (approximate): {}, {}".format(*st.session_state["my_loc"]))
        st.markdown("**Quick search: roads with 'ghat' in the name**")
        near_txt = st.text_input("Near (place name or lat,lon)", key="nr_near")
        near_km = st.slider("Search radius (km)", 5, 60, 25, key="nr_near_km")
        if st.button("Find ghat stretches"):
            try:
                c_ = parse_center(near_txt)
                with st.spinner("Asking OpenStreetMap..."):
                    st.session_state["ghat_sugg"] = nearby_ghats(c_[0], c_[1], near_km)
                st.session_state["ghat_sugg_none"] = not st.session_state["ghat_sugg"]
            except Exception as e_:  # bad text, place not found, or no internet
                st.session_state["ghat_sugg"] = []
                st.error(str(e_)[:300])
        sugg = st.session_state.get("ghat_sugg") or []
        if st.session_state.get("ghat_sugg_none") and not sugg:
            st.info("No road named 'ghat' within that radius. Try a larger radius or another place.")
        if sugg:
            def _use_stretch():
                g_ = sugg[st.session_state["nr_pick"]]
                st.session_state["nr_name"] = (re.sub(r"[^a-z0-9]", "", g_["name"].lower())[:20] or "ghat")
                st.session_state["nr_how"] = "Two points"
                st.session_state["nr_start"] = f"{g_['start'][0]:.5f},{g_['start'][1]:.5f}"
                st.session_state["nr_end"] = f"{g_['end'][0]:.5f},{g_['end'][1]:.5f}"

            st.selectbox("Suggested stretch", list(range(len(sugg))), key="nr_pick",
                         format_func=lambda i: f"{sugg[i]['name']}: {sugg[i]['span_km']} km, "
                                               f"{sugg[i]['from_you_km']} km from you")
            st.button("Use this stretch", on_click=_use_stretch)
            st.caption("Start and end are the two farthest points of the road with that name. "
                       "Check the stretch on openstreetmap.org, then press Download and analyse below.")
        st.markdown("**Deeper search: by height gain and sharp bends (slower, finds ghats without 'ghat' in the name)**")
        st.caption("Looks at the road network for big height gain and many sharp bends (not at road names). Slow, "
                   "needs internet; the results are leads to check on openstreetmap.org.")
        try:
            from streamlit_js_eval import get_geolocation
        except ImportError:
            get_geolocation = None
            st.caption("To use my location, run: pip install streamlit-js-eval")
        if get_geolocation is not None and st.checkbox("Use my location", key="dc_loc"):
            g_ = get_geolocation()
            if g_ and g_.get("coords"):
                st.session_state["dc_lat"] = f"{g_['coords']['latitude']:.5f}"
                st.session_state["dc_lon"] = f"{g_['coords']['longitude']:.5f}"
        dc_place = st.text_input("Place (village or town, or the ghat name)", key="dc_place")
        d1, d2 = st.columns(2)
        dc_lat = d1.text_input("Latitude", key="dc_lat")
        dc_lon = d2.text_input("Longitude", key="dc_lon")
        dc_km = st.slider("Radius (km)", 3, 30, 8, key="dc_km")
        if st.button("Discover stretches"):
            try:
                if dc_lat.strip() and dc_lon.strip():
                    c_ = parse_center(f"{dc_lat},{dc_lon}")
                else:
                    c_ = parse_center(dc_place)
                prog_ = st.empty()
                st.session_state["dc_found"] = discover(c_[0], c_[1], dc_km, progress=prog_.text)
                prog_.empty()
                st.session_state["dc_none"] = not st.session_state["dc_found"]
            except Exception as e_:
                st.session_state["dc_found"] = []
                st.error(str(e_)[:300])
        found = st.session_state.get("dc_found") or []
        if st.session_state.get("dc_none") and not found:
            st.info("No stretch with enough height gain and bends in that radius. Try a larger radius.")
        if found:
            def _use_candidate():
                c = found[st.session_state["dc_pick"]]
                st.session_state["nr_name"] = (re.sub(r"[^a-z0-9]", "", c.name.lower())[:20]
                                               or f"ghat{int(abs(c.start[0]) * 1000)}")
                st.session_state["nr_how"] = "Two points"
                st.session_state["nr_start"] = f"{c.start[0]:.5f},{c.start[1]:.5f}"
                st.session_state["nr_end"] = f"{c.end[0]:.5f},{c.end[1]:.5f}"
                st.session_state["dc_go"] = True

            st.selectbox("Candidate", list(range(len(found))), key="dc_pick",
                         format_func=lambda i: f"{found[i].name}: {found[i].length_km} km, "
                                               f"+{found[i].gain_m:.0f} m, {found[i].hairpins} sharp bends")
            st.button("Use this stretch and build", on_click=_use_candidate)
        st.markdown("**Or enter a road yourself**")
        nr_name = st.text_input("Short name (letters, no spaces)", "", key="nr_name")
        nr_how = st.radio("Find it by", ["Place name", "Two points"], horizontal=True, key="nr_how")
        if nr_how == "Place name":
            nr_place = st.text_input("Place (try the village name, e.g. Devimane, Karnataka)", key="nr_place")
            nr_ref = st.text_input("Road reference (needed with a place, e.g. NH 75 or NH 766E)", key="nr_ref")
            nr_start = nr_end = ""
        else:
            nr_start = st.text_input("Start lat,lon", key="nr_start")
            nr_end = st.text_input("End lat,lon", key="nr_end")
            nr_place = nr_ref = ""
        nr_dist = st.number_input("Search radius (m)", 1000, 15000, 5000, 500, key="nr_dist")
        ready = nr_name.strip().isalnum() and ((nr_place.strip() and nr_ref.strip()) if nr_how == "Place name" else (nr_start and nr_end))
        if nr_name.strip() and (ROOT / "outputs" / f"{nr_name.strip()}_v30" / "pullouts.csv").exists():
            st.info("This name already exists, so it is reused and not downloaded again. Pick it in Road above.")
        elif st.button("Download and analyse", disabled=not ready):
            with st.spinner("Working... this can take several minutes."):
                ok, msg = build_road(nr_name.strip(), nr_place.strip(), nr_start.strip(), nr_end.strip(),
                                     nr_ref.strip(), nr_dist)
            if ok:
                st.success("Road added. Choose it in the Road list.")
                st.rerun()
            else:
                st.error(msg)
        if st.session_state.pop("dc_go", False):
            if (ROOT / "outputs" / f"{nr_name.strip()}_v30" / "pullouts.csv").exists():
                st.info("A road with this name already exists, so it is reused. Pick it in Road above.")
            else:
                with st.spinner("Working... this can take several minutes."):
                    ok, msg = build_road(nr_name.strip(), "", nr_start.strip(), nr_end.strip(), "", nr_dist)
                if ok:
                    st.success("Road added. Choose it in the Road list.")
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("**Build a training dataset for the selected road**")
        st.caption("Replays every meeting under each yield option (3 seeds, 4 workers). Slow and CPU-heavy. "
                   "Simulator labels on assumed parameters, not real traffic.")
        ds_dir = Path(roads[name]).name
        ds_file = ROOT / "data" / "datasets" / f"{ds_dir}_meetings.csv"
        ds_proc = st.session_state.get("ds_proc")
        if st.button("Build dataset for this road (slow)", disabled=ds_proc is not None and ds_proc.poll() is None):
            ds_proc = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts" / "make_dataset.py"), "--road", ds_dir, "--seeds", "3",
                 "--workers", "4"], cwd=str(ROOT), env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.session_state["ds_proc"], st.session_state["ds_road"] = ds_proc, ds_dir

        @st.fragment(run_every=3)
        def ds_progress():
            p_, rid = st.session_state.get("ds_proc"), st.session_state.get("ds_road")
            if p_ is None:
                return
            f_ = ROOT / "data" / "datasets" / f"{rid}_meetings.csv"
            n_ = max(sum(1 for _ in open(f_, "rb")) - 1, 0) if f_.exists() else 0
            state = "running" if p_.poll() is None else ("done" if p_.returncode == 0 else "stopped with an error")
            st.caption(f"{rid}: {n_} meetings so far ({state}). Saved to data/datasets/{rid}_meetings.csv.")

        ds_progress()

st.caption(f"{name}: {road.length / 1000:.1f} km, {len(hp)} hairpins, {len(po)} assumed pull-outs, "
           f"{100 * road.blind.mean():.0f}% of the road blind at 30 km/h (assumed hillside distance 3 m).")

schedule, fuel_start = None, None
if scenario == "My vehicles":
    st.subheader("1. Choose your vehicles")
    preset = st.selectbox("Start from an example", list(PRESETS), key="preset",
                          help="Then edit the table: change a type, direction or start time, or add rows.")
    st.info("**Scenario:** " + PRESET_NOTES.get(preset, ""))
    st.write("A vehicle that starts at the bottom climbs; one that starts at the top descends. "
             "'start (s)' is when it enters the road.")
    default = pd.DataFrame({"vehicle": [v for v, _, _ in PRESETS[preset]],
                            "direction": [UP if d == "UP" else DOWN for _, d, _ in PRESETS[preset]],
                            "start (s)": [s for _, _, s in PRESETS[preset]],
                            "fuel (%)": [None] * len(PRESETS[preset])})
    edited = st.data_editor(
        default, num_rows="dynamic", width="stretch", key=f"veh_{preset}",
        column_config={
            "vehicle": st.column_config.SelectboxColumn(options=list(VTYPES), required=True),
            "direction": st.column_config.SelectboxColumn(options=[UP, DOWN], required=True),
            "start (s)": st.column_config.NumberColumn(min_value=0, max_value=int(duration), step=10, required=True),
            "fuel (%)": st.column_config.NumberColumn(min_value=0, max_value=100, step=5,
                                                      help="Fuel in the tank at the start. Empty = random."),
        })
    ud = up_direction(road)
    rows = edited.dropna(subset=["vehicle", "direction", "start (s)"])
    schedule = [(float(r["start (s)"]), ud if r.direction == UP else -ud, r.vehicle) for _, r in rows.iterrows()]
    # the simulator numbers vehicles in arrival order (sorted schedule): give each one its fuel level
    _fl = sorted(((float(r["start (s)"]), ud if r.direction == UP else -ud, r.vehicle, r.get("fuel (%)")) for _, r in rows.iterrows()),
                 key=lambda x: x[:3])
    fuel_start = {i: float(f) for i, (_, _, _, f) in enumerate(_fl) if f is not None and not pd.isna(f)}
    if not schedule:
        st.info("Add at least one vehicle.")
    elif len(schedule) == 1:
        st.info("With one vehicle nobody meets it. Add an oncoming vehicle (the other direction) to see a meeting.")

st.subheader("2. Run")
c1, c2 = st.columns([1, 1])
go = c1.button("Run simulation", type="primary", disabled=scenario == "My vehicles" and not schedule)
cmp_all = c2.button("Compare all 4 warning systems", disabled=scenario == "My vehicles" and not schedule)

if go or cmp_all:
    with st.spinner("Simulating..."):
        if go:
            sim, veh, meet, summ = run_one(road, po, hp, mode, priority, rsu, schedule, duration, rate, seed, who=who, wx=wx,
                                           fuel_start=fuel_start, pois=pois_df, low_km=float(low_km))
            st.session_state["res"] = dict(sim=sim, veh=veh, meet=meet, summ=summ, road=name, mode=mode,
                                           args=(road, po, mode, priority, rsu, schedule, duration, rate, seed, who, wx))
            st.session_state["t_slider"] = 0
            st.session_state.pop("cmp", None)
        else:
            rows_ = []
            for m_ in MODES:
                _, _, _, s_ = run_one(road, po, hp, m_, priority, rsu, schedule, duration, rate, seed, who=who, wx=wx)
                rows_.append(s_)
            st.session_state["cmp"] = pd.DataFrame(rows_)

if "cmp" in st.session_state:
    st.subheader("2b. Comparison of the four warning systems (same vehicles, same seed)")
    cdf = st.session_state["cmp"]
    st.dataframe(cdf, width="stretch", hide_index=True)
    st.bar_chart(cdf.set_index("mode")[["near_misses", "collisions"]], height=220, stack=False)
    st.caption("This is one scenario with one seed, so it shows what happened here, not which system is better. "
               "Use scripts/compare_modes.py with many seeds for conclusions.")

res = st.session_state.get("res")
if res and res["road"] == name:
    sim, veh, meet, summ = res["sim"], res["veh"], res["meet"], res["summ"]
    st.subheader(f"3. Result: {res['mode']}")
    if summ["collisions"]:
        st.error(f"{summ['collisions']} collision(s) and {summ['near_misses']} near-miss(es) in this run.")
    elif summ["near_misses"]:
        st.warning(f"No collision, but {summ['near_misses']} near-miss(es).")
    elif summ["meetings"]:
        st.success("Every meeting ended safely.")
    else:
        st.info("No two vehicles met in this run.")
    k = st.columns(6)
    k[0].metric("Vehicles finished", f"{summ['vehicles_done']} of {len(veh)}")
    k[1].metric("Meetings", summ["meetings"])
    k[2].metric("Near-misses", summ["near_misses"])
    k[3].metric("Collisions", summ["collisions"])
    k[4].metric("Deadlocks", summ["deadlocks"])
    k[5].metric("Mean wait (s)", "none finished" if pd.isna(summ["mean_wait_s"]) else summ["mean_wait_s"])
    if summ.get("diverted"):
        st.warning(f"{summ['diverted']} vehicle(s) took a diversion: the jam behind a stand-off grew past "
                   f"{sim.p.jam_limit_m / 1000:g} km, so they were warned before entering the ghat road. Each one's "
                   f"wait includes the {sim.p.detour_s / 60:g} min longer route (assumed).")
    if summ["vehicles_done"] + summ.get("diverted", 0) < len(veh):
        st.caption("Some vehicles had not reached the end when the time ran out. Raise Duration in the sidebar.")

    # >>> cartoon view (optional). To remove: delete this block, the cartoon.attach() lines in run_one,
    #     the "from ghat import anim as cartoon" import and ghat/anim.py. Nothing else depends on it.
    st.markdown("#### Cartoon view: watch this run")
    if st.toggle("Show the cartoon view", value=True, key="cartoon_on"):
        try:
            if getattr(sim, "anim", None):
                show_html(cartoon.html(cartoon.payload(sim, veh, meet, hairpins=hp, rsu=tuple(sim.p.rsu_s), pois=pois_df), 580), 580)
                st.caption("Side view of the hill (height exaggerated): uphill traffic starts on the left. Press Play; "
                           "zoom in to follow the vehicles. Bubbles show warnings, who gives way, stand-offs, collisions "
                           "and diversions to the other route.")
            else:
                st.caption("Press Run again to see the cartoon view of this run.")
        except Exception as e_:  # never let the cartoon view break the page
            st.caption(f"Cartoon view not available for this run ({str(e_)[:150]}).")
    # <<< cartoon view

    # >>> fuel and nearby places (optional). To remove: delete this block, the fuelmod.attach() lines in run_one,
    #     the sidebar "Fuel and nearby places" expander, the "fuel (%)" column, and ghat/fuel.py + ghat/pois.py.
    if getattr(sim, "fuel", None):
        st.markdown("#### Fuel and nearby places")
        try:
            notes_ = sim.fuel_notices
            for n_ in [n for n in notes_ if n["kind"].startswith("fuel")][:12]:
                (st.error if n_["kind"] in ("fuel_empty", "fuel_entry") else st.warning)(
                    f"**{n_['t']:.0f} s, {veh_name(veh, n_['vid'])}:** {n_['text']}")
            if not any(n["kind"].startswith("fuel") for n in notes_):
                st.success("Every vehicle had enough fuel for this ghat.")
            ft_ = fuelmod.fuel_table(sim, veh)
            st.dataframe(ft_, width="stretch", hide_index=True)
            st.bar_chart(ft_.set_index("vehicle")[["climbing_l", "descending_l", "idling_l"]].head(20), height=220)
            st.caption("Litres used on the ghat: climbing, descending and idling (waiting with the engine on). "
                       "Range = how far the fuel left lasts at the slope still ahead. All fuel figures are assumed.")
            if len(pois_df):
                st.markdown("**Places near this ghat** (shown to drivers only before entering or while waiting, "
                            "never while driving on the bends)")
                pv_ = pois_df.assign(**{"near km": (pois_df.s_m / 1000).round(2), "from road (km)": (pois_df.dist_road_m / 1000).round(2)})
                st.dataframe(pv_[["name", "kind", "category", "near km", "from road (km)"]], width="stretch", hide_index=True)
                for n_ in [n for n in notes_ if n["kind"] == "poi_wait"][:5]:
                    st.info(f"**{n_['t']:.0f} s, {veh_name(veh, n_['vid'])}:** {n_['text']}")
                st.caption("Place data (c) OpenStreetMap contributors (ODbL).")
            else:
                st.caption("No nearby places saved for this road: open 'Fuel and nearby places' in the sidebar and press "
                           "'Find fuel stations and tourist places' (needs internet), or run scripts/fetch_pois.py.")
        except Exception as e_:  # never let this add-on break the page
            st.caption(f"Fuel view not available for this run ({str(e_)[:150]}).")
    # <<< fuel and nearby places

    # >>> more chain of thought (optional): causes with replay, entry advice. Remove with ghat/cot_plus.py.
    try:
        inc_ = cotp.incidents(sim)
        if inc_:
            st.markdown("#### Why did it happen? (checked reasoning + replay)")
            st.caption("Each chain uses only the simulator's records and is checked. The replay runs the same vehicles and seed "
                       "again with one change, so 'what would have happened' is simulated, not guessed.")
            for a_, b_, k_ in inc_[:5]:
                cfk = "irc" if k_ == "deadlock" else "v2x"
                rec_ = sim.meetings[(min(a_, b_), max(a_, b_))]
                with st.expander(f"{k_.upper()}: {veh_name(veh, a_)} and {veh_name(veh, b_)} near km {rec_['s_m'] / 1000:.2f}"):
                    key_ = f"cf_{id(sim)}_{cfk}"
                    if st.button("Replay with " + ("IRC:52 passing places" if cfk == "irc" else "V2V + roadside units"),
                                 key=f"cfb_{a_}_{b_}"):
                        with st.spinner("Replaying the run..."):
                            st.session_state[key_] = cotp.replay(road, res["args"][1], hp, sim.p, res["args"][5], cfk)
                    cf_ = st.session_state.get(key_)
                    stp_, _ = cotp.incident_chain(sim, a_, b_, cf_, cfk if cf_ is not None else None)
                    for i_, t_ in enumerate(stp_, 1):
                        st.write(f"{i_}. {t_}")
                    ok_, pr_ = cotp.check_incident_chain(stp_, sim, a_, b_, cf_)
                    (st.success if ok_ else st.error)("checked: every number and comparison matches the records" if ok_
                                                      else "check failed: " + "; ".join(pr_))
        et_ = cotp.entry_table(sim, veh) if getattr(sim, "entry", None) else None
        if et_ is not None and len(et_):
            st.markdown("#### Should I enter the ghat now? (advice for every arriving vehicle)")
            st.dataframe(et_, width="stretch", hide_index=True)
            pick_ = st.selectbox("See the full reasoning for", list(range(len(sim.entry))), key="entry_pick",
                                 format_func=lambda i: f"{et_.vehicle[i]} at {et_.arrived_s[i]:.0f} s: {et_.decision[i]}")
            for i_, t_ in enumerate(sim.entry[pick_]["steps"], 1):
                st.write(f"{i_}. {t_}")
            st.caption("Advice only: it weighs fuel, the jam and the diversion limit, a stand-off, oncoming traffic and the "
                       "weather. 'What happened' shows what the simulated driver actually did.")
            okE_, prE_ = cotp.check_entry(sim, veh)
            (st.success if okE_ else st.error)("checked: every comparison is true and 'take the other route' matches the "
                                               "vehicles the simulator diverted" if okE_ else "check failed: " + "; ".join(prE_[:3]))
    except Exception as e_:  # never let this add-on break the page
        st.caption(f"Extra reasoning not available for this run ({str(e_)[:150]}).")
    # <<< more chain of thought

    # >>> conditions, prevention, routing, voice (optional add-on)
    try:
        bl_f = Path(roads[name]) / "blindspots.csv"
        blind_df = pd.read_csv(bl_f) if bl_f.exists() else None
        ct_ = condmod.conditions_table(sim, blind_df, max_n=10)
        if len(ct_):
            st.markdown("#### Conditions ahead: safe speed for the weather and the road surface")
            st.caption("Stopping distance = reaction + braking on this grip. If it is longer than the distance the driver can "
                       "see, the safe speed is lower. Grip per surface is ASSUMED; blind stretches and rough stretches shown.")
            st.dataframe(ct_.drop(columns=["steps"]), width="stretch", hide_index=True)
            i_ = st.selectbox("See the reasoning for", list(range(len(ct_))), key="cond_pick",
                              format_func=lambda i: f"km {ct_.km[i]} {ct_.direction[i]}: {ct_.safe_kmh[i]} km/h")
            for k_, t_ in enumerate(ct_.steps[i_], 1):
                st.write(f"{k_}. {t_}")
            (st.success if ct_.checked[i_] else st.error)("checked: every number and comparison is recomputed" if ct_.checked[i_]
                                                         else "check failed")
        la_ = getattr(sim, "lookahead_log", [])
        if sim.p.lookahead or sim.p.entry_turns:
            st.markdown("#### Trouble stopped before it happened (look-ahead and fair turns)")
            n_po = sum(e["kind"] == "pullout" for e in la_)
            st.write(f"{n_po} vehicle(s) waited in a pull-out before a one-lane stretch with oncoming traffic; "
                     f"{len(la_) - n_po} waited at an entrance for their turn. Deadlocks in this run: {summ['deadlocks']}.")
            if la_:
                j_ = st.selectbox("See the reasoning for", list(range(len(la_))), key="la_pick",
                                  format_func=lambda i: f"{la_[i]['t']:.0f} s: {veh_name(veh, la_[i]['vid'])} "
                                                        f"({'pull-out' if la_[i]['kind'] == 'pullout' else 'entrance'})")
                hs_ = prevmod.hold_chain(sim, la_[j_])
                for k_, t_ in enumerate(hs_, 1):
                    st.write(f"{k_}. {t_}")
                okh_, ph_ = prevmod.check_hold_chain(hs_, sim, la_[j_])
                (st.success if okh_ else st.error)("checked against the simulator's log" if okh_ else "check failed: " + "; ".join(ph_))
        if sim.p.route_aware:
            st.markdown("#### Route choice")
            rl_ = getattr(sim, "route_log", [])
            st.write(f"{len(rl_)} vehicle(s) took the other route because it was expected to be faster than waiting.")
            if rl_:
                r_ = st.selectbox("See the reasoning for", list(range(len(rl_))), key="rt_pick",
                                  format_func=lambda i: f"{rl_[i]['t']:.0f} s: {veh_name(veh, rl_[i]['vid'])}")
                rs_ = prevmod.route_chain(sim, rl_[r_])
                for k_, t_ in enumerate(rs_, 1):
                    st.write(f"{k_}. {t_}")
                okr_, pr2_ = prevmod.check_route_chain(rs_, rl_[r_])
                (st.success if okr_ else st.error)("checked: the sums and the comparison are recomputed" if okr_
                                                   else "check failed: " + "; ".join(pr2_))
            w_end, _ = sim.wait_estimate(sim.up_dir)
            rows_, rst_ = prevmod.compare_routes(sim.free_s[("car", sim.up_dir)], w_end, routes, rain=sim.p.friction < 0.38)
            st.caption("A car arriving at the bottom at the end of the run: " + " ".join(rst_))
        ab_ = getattr(sim, "amb_log", [])
        if sim.p.ambulance_priority:
            st.markdown("#### 🚑 Ambulance priority")
            amb_rows = veh[veh.vtype == "ambulance"]
            for r_ in amb_rows.itertuples():
                free_ = sim.free_s[("ambulance", r_.dir)]
                st.write(f"{veh_name(veh, r_.vid)}: " + (f"trip {r_.t_exit - r_.t_arrive:.0f} s (free road {free_:.0f} s)"
                                                       if r_.state == "done" else f"still {r_.state} when the run ended"))
            from collections import Counter as _C
            c_ = _C(e["kind"] for e in ab_)
            st.write(f"Instructions sent: {c_.get('queue_jump', 0)} moved to the front of the queue, {c_.get('make_way', 0)} "
                     f"vehicle(s) ahead pulled in, {c_.get('oncoming_wait', 0)} oncoming vehicle(s) waited, "
                     f"{c_.get('entry_hold', 0)} held at an entrance.")
            if ab_:
                a_ = st.selectbox("See the reasoning for", list(range(len(ab_))), key="amb_pick",
                                  format_func=lambda i: f"{ab_[i]['t']:.0f} s: {veh_name(veh, ab_[i]['vid'])} "
                                                        f"({ab_[i]['kind'].replace('_', ' ')})")
                as_ = prevmod.amb_chain(sim, ab_[a_])
                for k_, t_ in enumerate(as_, 1):
                    st.write(f"{k_}. {t_}")
                oka_, pa_ = prevmod.check_amb_chain(as_, sim, ab_[a_])
                (st.success if oka_ else st.error)("checked against the simulator's log" if oka_ else "check failed: " + "; ".join(pa_))
        if st.session_state.get("voice_on"):
            st.markdown("#### 🔊 Voice alerts")
            holds_v = [(e["t"], prevmod.hold_chain(sim, e)[-1]) for e in la_[:6]]
            routes_v = [(r, " ".join(prevmod.route_chain(sim, r))) for r in getattr(sim, "route_log", [])[:4]]
            vl_ = voicemod.lines_from(driver_warnings(meet, veh)[:6],
                                      make_alerts(meet, veh, getattr(sim, "diversions", []), sim.p.jam_limit_m, sim.p.detour_s)[:4],
                                      ct_ if len(ct_) else None, holds_v, routes_v,
                                      amb=[(e["t"], " ".join(prevmod.amb_chain(sim, e))) for e in ab_[:6]])
            show_html(voicemod.html(vl_, st.session_state.get("voice_lang", "en-IN")), min(80 + 34 * len(vl_), 460))
            bad_ = sum(not x[3] for x in vl_)
            st.caption("Each spoken line may use only numbers from its checked alert" +
                       (f"; {bad_} line(s) failed that check and are not spoken." if bad_ else "; all lines passed.") +
                       " Tick '🔊 voice' in the cartoon view to hear warnings while it plays.")
    except Exception as e_:  # never let this add-on break the page
        st.caption(f"Conditions / prevention view not available for this run ({str(e_)[:150]}).")
    # <<< conditions, prevention, routing, voice

    # ---- statistics, warnings and the action to take
    S = make_stats(meet, veh)
    alert_list = make_alerts(meet, veh, getattr(sim, "diversions", []), sim.p.jam_limit_m, sim.p.detour_s)
    st.markdown("#### Safety statistics")
    g = st.columns(6)
    g[0].metric("Vehicles collided", S["vehicles_collided"], help="Distinct vehicles involved in a collision.")
    g[1].metric("Collisions", S["collisions"])
    g[2].metric("Warned before contact", f"{S['collisions_warned']} of {S['collisions']}",
                help="Collisions where the V2V/roadside warning reached a driver before the vehicles touched.")
    g[3].metric("Warning lead (s)", "none" if pd.isna(S["mean_warning_lead_s"]) else S["mean_warning_lead_s"],
                help="Average seconds between the first warning and the collision.")
    g[4].metric("Deadlock warnings", S["deadlock_warnings"],
                help="Pairs stuck facing each other for about a minute, before it became a full deadlock.")
    g[5].metric("Deadlocks", S["deadlocks"])
    if not res["mode"].startswith("v2v"):
        st.caption("This warning system sends no radio warnings: drivers only know about each other when they see "
                   "each other, so 'warned before contact' stays at zero. Choose a v2v mode to compare.")
    if alert_list:
        top = alert_list[0]
        box_ = st.error if top["level"] >= 3 else st.warning
        box_(f"### {top['headline']}\n\n**{top['action']}**\n\n{top['detail']}")
        with st.expander(f"All alerts and actions ({len(alert_list)})", expanded=len(alert_list) > 1):
            for a_ in sorted(alert_list, key=lambda r: r["t"]):
                icon = {"collision": "🛑", "deadlock": "⛔", "deadlock_warning": "⚠️", "near_miss": "🟠", "diversion": "↪️"}[a_["kind"]]
                st.markdown(f"{icon} **{a_['t']:.0f} s: {a_['headline']}**  \n**Action:** {a_['action']}  \n{a_['detail']}")
    else:
        st.success("No alerts: nothing needed an emergency action in this run.")

    dw = driver_warnings(meet, veh)
    st.markdown("#### Warnings sent to the drivers before they meet")
    if not res["mode"].startswith("v2v"):
        st.caption("This warning system sends no radio messages, so no driver is warned in advance. "
                   "Pick a v2v mode in the sidebar to see the messages.")
    elif not dw:
        st.caption("No pair of vehicles needed a warning in this run.")
    else:
        for w_ in dw:
            (st.error if w_["too_late"] else st.warning)(
                f"**{w_['t']:.0f} s: {w_['headline']}**  \n{w_['message']}  \n**Action:** {w_['action']}  \n{w_['outcome']}")

    if res["mode"].startswith("v2v"):
        rel_, holds_ = getattr(sim, "relays", []), getattr(sim, "holds", [])
        if rel_ or holds_:
            with st.expander(f"Relayed warnings and entry holds ({len(rel_)} + {len(holds_)})"):
                for t_, f_, o_, x_ in rel_:
                    st.markdown(f"📡 **{t_:.0f} s:** {veh_name(veh, f_)} was warned about {veh_name(veh, o_)} by the vehicles "
                                f"ahead in its queue, about {x_:.0f} m earlier than its own 200 m.")
                for h_ in holds_:
                    st.markdown(f"✋ **{h_['t']:.0f} s:** {veh_name(veh, h_['vid'])} was told to wait at the road end: "
                                f"{veh_name(veh, h_['other'])} was {h_['gap_m']:.0f} m ahead coming the other way.")

    st.markdown("**Watch it play.** Letters: C car, M two-wheeler, T truck, B bus, A ambulance, with the vehicle "
                "number. Blue goes uphill, orange goes downhill.")

    def jump():
        i = st.session_state.get("jump_to")
        if i is not None and len(meet):
            tt = float(meet.sort_values("t").iloc[i]["t"])
            st.session_state["t_slider"] = int(max(0, round((tt - 30) / 5) * 5))

    if len(meet):
        ms = meet.sort_values("t").reset_index(drop=True)
        labels = [f"{r.t:.0f} s: {'collision' if r.collision else 'near-miss' if r.near_miss else 'safe'} "
                  f"(vehicles {int(r.a)} and {int(r.b)})" for r in ms.itertuples()]
        st.selectbox("Jump to a meeting", range(len(labels)), format_func=lambda i: labels[i],
                     key="jump_to", on_change=jump, index=None, placeholder="Pick a meeting to watch")
    st.session_state["t_slider"] = min(int(st.session_state.get("t_slider", 0)), int(duration))
    t = st.slider("Time (s)", 0, int(duration), step=5, key="t_slider")
    for w_ in [w_ for w_ in dw if w_["t"] <= t <= w_["t_end"]]:
        st.error(f"**Warning on the drivers' screens at {t} s: {w_['headline']}**  \n{w_['message']}  \n**Action:** {w_['action']}")
    cp, cs = st.columns([1, 4])
    play = cp.button("Play from here")
    speed = cs.select_slider("Play speed", ["slow", "normal", "fast"], value="normal", label_visibility="collapsed")
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**What happened (plain language)**")
        box = st.container(height=520)
        with box:
            if len(meet):
                for m in meet.sort_values("t").itertuples():
                    flag = "🔴 " if m.collision else "🟠 " if m.near_miss else ""
                    st.write(flag + meeting_text(m, veh))
            else:
                st.write("No two vehicles met on the road in this run.")
        st.caption("Fixed templates over the simulator log. A language-model explanation of each decision is a "
                   "later step of the project.")
    with left:
        holder = st.empty()
        holder.pyplot(draw_map(road, po, rsu, sim, veh, t, res["mode"] == "v2v_rsu"))
        if play:
            import io
            from matplotlib import font_manager
            from PIL import ImageFont
            font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 13)
            tr_ = pd.DataFrame(sim.track, columns=["t", "vid", "dir", "pos"])
            last = int(min(duration, (tr_.t.max() if len(tr_) else duration) + 20))
            step = {"slow": 5, "normal": 10, "fast": 30}[speed]
            base, to_px, x0, y0 = base_image(road, po, rsu, res["mode"] == "v2v_rsu")
            clock = st.empty()
            for tt in range(int(t), last + 1, step):
                frame = fast_frame(base, to_px, x0, y0, road, sim, veh, tt, font)
                holder.image(frame, width="stretch")
                clock.caption(f"time {tt} s ({tt / 60:.1f} min)")
                time.sleep(0.03)

    with st.expander("Time-space diagram"):
        st.pyplot(draw_time_space(road, po, sim, meet))
    with st.expander("Vehicle table"):
        st.dataframe(veh, width="stretch", hide_index=True)
    st.download_button("Download this run's meetings (CSV)", meet.to_csv(index=False).encode(),
                       file_name=f"meetings_{name}_{res['mode']}.csv", mime="text/csv")


# ---------------------------------------------------------------- 4. explain a decision
class _LiveSim(DatasetSim):
    """Same run as Sim (decisions are not delayed), but records the situation at each meeting. No labels."""

    def __init__(self, *a, **k):
        super().__init__(*a, meet_gap_m=1e9, **k)

    def _before_decide(self, ctx, i):
        v, o = ctx["pairs"][i]
        k = self.key(v, o)
        if k in self.labelled or not self.will_decide(v, o):
            return
        self.labelled.add(k)
        A, B = (v, o) if v.dir == self.up_dir else (o, v)
        self.rows.append(features(self, A, B))


def live_meetings(res):
    if "rows" not in res:
        road_, po_, mode_, prio_, rsu_, sched_, dur_, rate_, seed_, who_, wx_ = res["args"]
        p = SimParams(mode=mode_, priority=prio_, seed=seed_, duration_s=float(dur_),
                      arrival_rate_vph=float(rate_), rsu_s=tuple(rsu_), who_yields=who_, **(wx_ or {}))
        sim_ = _LiveSim(road_, po_, p, sched_)
        sim_.road_id = res["road"]
        sim_.run()
        res["rows"] = pd.DataFrame(sim_.rows)
    return res["rows"]


@st.cache_data
def load_meetings():
    df = pd.read_csv(ROOT / "data" / "datasets" / "meetings.csv")
    return df[df.n_actions >= 2].reset_index(drop=True)


TRUST_TEXT = {"ok": "Accepted: the message looks plausible.",
              "position off the road": "Ignored: the position is not on the road.",
              "speed out of range": "Ignored: the speed is negative or over 100 km/h.",
              "timestamp too old": "Ignored: the message is more than 10 s old.",
              "missing or bad field": "Ignored: a field is missing or not a number.",
              "non-finite field": "Ignored: a field is not a number."}

st.subheader("4. Explain a decision")
with st.expander("Rule-based who-yields decision and explanation"):
    st.caption("Simulator meetings on assumed parameters, not real traffic. Rule v2 and its wording are fixed "
               "templates, unverified vs IRC:SP:48. The cost-based best action ignores ambulance urgency.")
    length = 7300.0
    live = res["args"] and res.get("road") == name if res else False
    src = st.radio("Meetings from", ["The run above", "Saved dataset (3 roads)"], horizontal=True,
                   key="exp_src") if live else "Saved dataset (3 roads)"
    if src == "The run above":
        with st.spinner("Replaying the run to record its meetings..."):
            md = live_meetings(res)
        if md.empty:
            st.info("The run above had no meetings, so there is nothing to explain.")
            md = None
    elif (ROOT / "data" / "datasets" / "meetings.csv").exists():
        md = load_meetings()
        md = md.assign(**{"road": md.road}).copy()
    else:
        st.info("data/datasets/meetings.csv not found.")
        md = None
    if md is not None:
        if src == "The run above":
            sub = md
        else:
            road_x = st.selectbox("Road", list(dict.fromkeys(md.road)), key="exp_road")
            sub = md[md.road == road_x]
        pick = st.selectbox("Meeting", list(sub.index), key="exp_meet_" + ("live" if src == "The run above" else "ds"),
                            format_func=lambda i: f"{sub.at[i, 'road']}, {sub.at[i, 't_s']:.0f} s, "
                                                  f"{sub.at[i, 'a_type']} vs {sub.at[i, 'b_type']}")
        r = sub.loc[pick]
        length = float(r.road_len)
        act = decide(r)
        steps = explain(r, act)
        ok, problems = validate(steps, r, act)
        st.markdown("**Rule v2 says: " + (act.replace("_", " ") if act else "no action possible") + "**")
        st.caption("A = uphill vehicle, B = downhill vehicle.")
        for i, s_ in enumerate(steps, 1):
            st.write(f"{i}. {s_['text']}")
        if ok:
            st.success("checked: matches the rule and the feasible options")
        else:
            st.error("check failed: " + "; ".join(problems))
        try:
            wn_ = cotp.why_not(r)
            if wn_:
                st.markdown("**Why not the other options?**")
                for it_ in wn_:
                    st.write("- " + it_["text"])
                okw_, pw_ = cotp.check_why_not(wn_, r)
                st.caption("checked" if okw_ else "check failed: " + "; ".join(pw_))
        except Exception:
            pass
        if st.checkbox("Reword it with a local AI model (Ollama, optional)", key="exp_ai",
                       help="Needs Ollama running on this computer (ollama pull llama3.2:1b). The AI text is shown only "
                            "if it passes the same check; otherwise the template text is kept."):
            with st.spinner("Asking the local AI model..."):
                txt_, src_, why_ = paraphrase(steps, r, act)
            if src_ == "ai":
                st.info("**AI wording (passed the check):** " + txt_)
            else:
                st.warning("Kept the template text: " + "; ".join(why_))
        if st.checkbox("Step-by-step AI reasoning (chain of thought, Ollama, experimental)", key="exp_cot",
                       help="A local AI model reasons step by step to its own decision. Every chain is checked: invented "
                            "numbers, an unusable pull-out or a conclusion that does not match the decision are rejected. "
                            "With several chains, the majority of the checked ones is used; if they disagree, rule v2 is used."):
            k_ = st.slider("Reasoning chains to compare (self-consistency)", 1, 5, 3, key="cot_k")
            sty_ = st.radio("Prompt", ["open: goals only", "rules: road rules given"], horizontal=True, key="cot_style")
            with st.spinner(f"Asking the local AI model {k_} time(s)..."):
                cr_ = cot_decide(r, ollama_llm(temperature=0.7), k=k_, style=sty_.split(":")[0])
            fa_ = (cr_["action"] or "none").replace("_", " ")
            if cr_["source"] == "ai":
                st.success(f"**AI decision: {fa_}** (checked; {cr_['agreement']:.0%} of the chains agree)")
            else:
                st.warning(f"**Unsure, so rule v2 is used: {fa_}** ({cr_['source'].replace('rule: ', '')})")
            for i_, c_ in enumerate(cr_["chains"], 1):
                with st.expander(f"Chain {i_}: {(c_['action'] or 'no decision').replace('_', ' ')} - "
                                 f"{'passed the check' if c_['valid'] else 'rejected'}"):
                    st.text(c_["text"] or "(no answer)")
                    if c_["problems"]:
                        st.caption("Checker: " + "; ".join(c_["problems"]))
            if "label" in r.index:
                st.caption(f"Simulator's best action for this meeting: {r.label.replace('_', ' ')}. "
                           "Run scripts/cot_experiment.py to measure this over many meetings.")
        if "label" in r.index:
            best = r.label.replace("_", " ")
            cost_rule = r[f"cost_{act}"] if act else float("nan")
            c1, c2 = st.columns(2)
            c1.metric("Simulator's best action (lowest cost)", best, f"cost {r.label_cost:.0f}", delta_color="off")
            extra = cost_rule - r.label_cost
            if abs(extra) < 1e-6:
                c2.metric("Cost of the rule's action", f"{cost_rule:.0f}")
                c2.caption("Same cost as the best action.")
            else:
                c2.metric("Cost of the rule's action", f"{cost_rule:.0f}", f"{extra:+.0f} vs best", delta_color="inverse")
            if act and act != r.label and cost_rule - r.label_cost > 1e-6:
                st.warning("The rule and the cost-based best action disagree here.")
            else:
                st.caption("The rule's action is as cheap as the best one here.")
        else:
            st.caption("Rule v2 is a suggestion: the run above used the simulator's own priority rules, so who yields "
                       "there can differ. ")
            st.caption("This meeting comes from your run, so there is no cost comparison "
                       "(that needs the slow what-if replays used for the saved dataset).")

    st.markdown("**Test a warning message**")
    st.caption("Message format is assumed: position along the road, speed, age, sideways offset.")
    f1, f2, f3, f4 = st.columns(4)
    pos_m = f1.number_input("Position (m)", value=100.0, step=10.0)
    spd = f2.number_input("Speed (km/h)", value=30.0, step=5.0)
    age = f3.number_input("Age (s)", value=1.0, step=1.0)
    off = f4.number_input("Sideways offset (m)", value=0.0, step=1.0)
    ok_t, why_t = trust_check({"pos_m": pos_m, "speed_kmh": spd, "t": 1000.0 - age, "offset_m": off},
                              length, now=1000.0)
    (st.success if ok_t else st.warning)(f"{TRUST_TEXT.get(why_t, why_t)} (road length {length:.0f} m)")
    with st.expander("Check it against the same vehicle's previous message (step by step)"):
        g1, g2, g3 = st.columns(3)
        ppos = g1.number_input("Previous position (m)", value=float(pos_m) - 20.0, step=10.0, key="prev_pos")
        pspd = g2.number_input("Previous speed (km/h)", value=float(spd), step=5.0, key="prev_spd")
        pgap = g3.number_input("Seconds between the two messages", value=2.0, step=0.5, key="prev_gap")
        ok_c, why_c, steps_c = trust_chain({"pos_m": pos_m, "speed_kmh": spd, "t": 1000.0 - age, "offset_m": off},
                                           {"pos_m": ppos, "speed_kmh": pspd, "t": 1000.0 - age - pgap}, length, now=1000.0)
        for i_, s_ in enumerate(steps_c, 1):
            st.write(f"{i_}. {'✅' if s_['ok'] else '❌'} {s_['text']}")
        (st.success if ok_c else st.error)("Accept the message." if ok_c else f"Ignore the message: {why_c}.")
    with st.expander("Cross-check it with witnesses: roadside units and nearby vehicles (ghost / Sybil)"):
        st.caption("Witnesses near the claimed position should hear the vehicle at a distance that matches the claim. "
                   "Roadside units from the sidebar list (or one every 500 m), 300 m radio range, assumed.")
        h1, h2, h3 = st.columns(3)
        w0_ = float(rsu[0]) if rsu else 500.0
        claim_ = h1.number_input("Claimed position (m)", value=w0_, step=50.0, key="w_claim")
        true_ = h2.number_input("Where the transmitter really is (m)", value=w0_, step=50.0, key="w_true")
        n_id_ = h3.number_input("Identities sent from that transmitter", 1, 5, 1, key="w_ids")
        wit_ = [dict(wid=f"RSU {x:.0f} m", pos=float(x), kind="rsu") for x in (rsu or np.arange(0, length + 1, 500.0))]
        rd_ = cotp.witness_readings(true_, wit_)
        okw_, whyw_, stw_ = cotp.corroborate(claim_, rd_)
        for i_, t_ in enumerate(stw_, 1):
            st.write(f"{i_}. {t_}")
        msgs_ = [dict(id=f"ID{k + 1}", claim_pos=claim_ if k == 0 else claim_ + 300.0 * k, readings=rd_) for k in range(int(n_id_))]
        syb_ = cotp.sybil_groups(msgs_)
        for ids_, _, sst_ in syb_:
            for t_ in sst_:
                st.write("- " + t_)
        (st.success if okw_ and not syb_ else st.error)(
            "Accept: the witnesses confirm it." if okw_ and whyw_ == "ok" and not syb_ else
            "Accept with care: no witness covers that position." if okw_ and not syb_ else
            "Ignore: " + ("several identities from one transmitter (Sybil)" if syb_ else whyw_) + ".")
