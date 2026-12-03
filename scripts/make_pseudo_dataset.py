"""Build the PSEUDO (made-up) dataset used to cross-verify every feature. Text/number CSVs only, no images.

    python scripts/make_pseudo_dataset.py            (then: python scripts/verify_pseudo.py)

Everything here is generated with fixed seeds, so the same files come out every time. Nothing is real traffic.
Files written to data/pseudo/:
  pseudo_road_truth.json     ground truth of the made-up road (hairpin positions, crest)
  pseudo_scenarios.csv       one row per scenario: group, warning system, rules, jam limit, IRC, weather, radio...
  pseudo_vehicles.csv        one row per vehicle: scenario, type, direction (UP/DOWN), arrival time (s)
  pseudo_v2v_messages.csv    radio messages with injected faults and the expected trust_check answer
  pseudo_meetings.csv        give-way situations (two vehicles, speeds, gap, sight, pull-out distances, feasibility)
  pseudo_weather.csv         weather readings with the expected friction and fog limit
  pseudo_v2v_tracks.csv      message SEQUENCES per sender with planted attacks (teleport, speed lie, replay, ghost, stale)
  pseudo_v2v_witness.csv     messages with WITNESS readings (roadside units + nearby vehicles): honest, ghost, Sybil
  pseudo_v2v_witness_readings.csv   one row per (message, witness): heard? measured distance
The road itself goes through the normal pipeline: data/roads/pseudo_ghat.csv -> outputs/pseudo_ghat_v30/.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat.synth import make_synthetic_ghat  # noqa: E402

OUT = ROOT / "data" / "pseudo"
TYPES = ["car", "two_wheeler", "truck", "bus", "ambulance"]
MIX = [0.45, 0.25, 0.12, 0.13, 0.05]


def road():
    df, meta = make_synthetic_ghat(seed=21, n_hairpins=10, crest=True)
    rd = ROOT / "data" / "roads"
    rd.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, name="pseudo_ghat", note="PSEUDO road for cross-verification. Not a real location.")
    df.to_csv(rd / "pseudo_ghat.csv", index=False)
    (rd / "pseudo_ghat.json").write_text(json.dumps(meta, indent=2))
    (OUT / "pseudo_road_truth.json").write_text(json.dumps(meta, indent=2))
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts" / "detect_blindspots.py"), "--road", "pseudo_ghat", "--speed", "30"], check=True)
    subprocess.run([py, "-m", "ghat.pullouts", "--road-dir", str(ROOT / "outputs" / "pseudo_ghat_v30")], check=True, cwd=ROOT)


def scenarios(rng):
    S, V = [], []

    def add(group, check, vehicles, **kw):
        sid = f"S{len(S) + 1:03d}"
        row = dict(scenario_id=sid, group=group, mode="v2v_rsu", priority=False, who_yields="default",
                   jam_limit_m=2000.0, detour_s=900.0, irc=False, friction=0.38, vis_cap_m=np.nan,
                   min_warn_m=200.0, queue_gap_m=200.0, p_loss=0.0, delay_s=0.0, seed=1, duration_s=2400.0,
                   arrival_rate_vph=0.0, expected=check)
        row.update(kw)
        S.append(row)
        for n, (vt, d, t) in enumerate(vehicles):
            V.append(dict(scenario_id=sid, vehicle_no=n, vtype=vt, direction=d, arrival_s=float(t)))
        return sid

    # A. two-vehicle meetings, every one run under all 4 warning systems (paired)
    for k in range(15):
        a, b = rng.choice(TYPES, p=MIX), rng.choice(TYPES, p=MIX)
        veh = [(a, "UP", 0), (b, "DOWN", int(rng.integers(0, 400)))]
        for m in ("no_warning", "cautious", "v2v_no_rsu", "v2v_rsu"):
            add(f"A_pair_{k:02d}", "warnings: v2v_rsu has no more collisions than no_warning; v2v meetings are warned",
                veh, mode=m, min_warn_m=200.0 if m.startswith("v2v") else 0.0)
    # B. ambulance meets a heavy vehicle, priority rules on
    for k in range(8):
        hv = rng.choice(["truck", "bus", "car"])
        up_amb = bool(k % 2)
        veh = [("ambulance", "UP", 0), (hv, "DOWN", int(rng.integers(0, 300)))] if up_amb else \
              [(hv, "UP", 0), ("ambulance", "DOWN", int(rng.integers(0, 300)))]
        add(f"B_ambulance_{k}", "priority: the ambulance is not the vehicle that gives way", veh, priority=True)
    # C. long jam with different jam limits (same traffic)
    jam = [("truck", "UP", 0), ("bus", "UP", 20), ("truck", "DOWN", 0), ("bus", "DOWN", 20)] + \
          [(["car", "car", "truck", "bus"][i % 4], "UP" if i % 2 else "DOWN", 250 + 25 * i) for i in range(40)]
    for lim in (0.0, 500.0, 1000.0, 2000.0):
        add(f"C_jam_limit_{int(lim)}", "diversion: only beyond the limit; never enter; wait includes detour; none when limit 0",
            jam, jam_limit_m=lim)
    # D. random traffic, as built vs IRC:52 passing places (paired seeds)
    for seed in (1, 2, 3):
        for irc in (False, True):
            add(f"D_irc_seed{seed}", "IRC: >= 2 passing places/km and one at every hairpin; compare waits", [],
                irc=irc, seed=seed, arrival_rate_vph=12.0, duration_s=1800.0, priority=True)
    # E. weather: dry / rain / heavy rain + fog, same traffic, no warnings
    wx = [(0.38, np.nan, "dry"), (0.30, np.nan, "rain"), (0.25, 60.0, "heavy rain + fog")]
    for seed in (4, 5):
        for fr, cap, name in wx:
            add(f"E_weather_{name}_seed{seed}", "weather: wetter road never makes stopping easier", [], mode="no_warning",
                friction=fr, vis_cap_m=cap, seed=seed, arrival_rate_vph=15.0, duration_s=1800.0, min_warn_m=0.0)
    # F. radio realism: message loss and delay must not change the traffic itself
    for loss, dl in ((0.0, 0.0), (0.3, 0.0), (0.6, 2.0)):
        add(f"F_radio_loss{int(loss * 100)}_delay{int(dl)}", "radio: same arrivals for every loss/delay; still warned",
            [], seed=6, arrival_rate_vph=15.0, duration_s=1800.0, p_loss=loss, delay_s=dl)
    # G. keep-left: same traffic with the priority rules on, read pull-out sides
    for seed in (7, 8):
        add(f"G_keepleft_seed{seed}", "keep_left: with priority rules, yields into a bay on the yielder's left dominate",
            [], seed=seed, arrival_rate_vph=15.0, duration_s=1800.0, priority=True)
    return pd.DataFrame(S), pd.DataFrame(V)


def messages(rng, n=300, length=10000.0, now=1_000_000.0):
    rows = []
    faults = ["none"] * 6 + ["off_road", "negative_pos", "too_fast", "negative_speed", "too_old", "nan", "sideways"]
    for i in range(n):
        f = faults[int(rng.integers(len(faults)))]
        pos, spd, age, off = rng.uniform(0, length), rng.uniform(0, 60), rng.uniform(0, 8), rng.uniform(-5, 5)
        if f == "off_road":
            pos = length + rng.uniform(50, 500)
        elif f == "negative_pos":
            pos = -rng.uniform(10, 300)
        elif f == "too_fast":
            spd = rng.uniform(120, 250)
        elif f == "negative_speed":
            spd = -rng.uniform(1, 30)
        elif f == "too_old":
            age = rng.uniform(15, 120)
        elif f == "nan":
            spd = np.nan
        elif f == "sideways":
            off = rng.choice([-1, 1]) * rng.uniform(20, 80)
        rows.append(dict(msg_id=f"M{i:04d}", pos_m=round(pos, 1), speed_kmh=round(spd, 1) if np.isfinite(spd) else np.nan,
                         t=now - age, offset_m=round(off, 1), injected_fault=f, expected_ok=f == "none",
                         road_length_m=length, now=now))
    return pd.DataFrame(rows)


def meetings(rng, n=400):
    rows = []
    for i in range(n):
        at, bt = rng.choice(TYPES, p=MIX), rng.choice(TYPES, p=MIX)
        r = dict(meeting_id=f"G{i:04d}", a_type=at, b_type=bt, a_heavy=int(at in ("truck", "bus")), b_heavy=int(bt in ("truck", "bus")),
                 a_speed=round(rng.uniform(2, 8.5), 2), b_speed=round(rng.uniform(2, 8.5), 2), gap_m=round(rng.uniform(20, 400), 1),
                 a_vis=round(rng.uniform(15, 250), 1), b_vis=round(rng.uniform(15, 250), 1),
                 blind_between=int(rng.random() < 0.6), blind_mid=int(rng.random() < 0.3))
        for x in ("a", "b"):
            for side in ("ahead", "behind"):
                ok = rng.random() < 0.7
                r[f"{x}_po_{side}_m"] = round(rng.uniform(5, 700), 1) if ok else np.nan
                r[f"feasible_{x.upper()}_{side}"] = int(ok)
        rows.append(r)
    return pd.DataFrame(rows)


def tracks(rng, senders=80, per=10, length=3600.0):
    """Each sender drives at a steady speed and reports every 0.5-2 s. Some senders have ONE attacked message."""
    rows, attacks = [], ["teleport", "speed_lie", "replay", "ghost_offroad", "stale"]
    for k in range(senders):
        v = rng.uniform(10, 40) / 3.6 * rng.choice([-1, 1])
        pos, t = rng.uniform(400, length - 400), 1_000_000.0 + rng.uniform(0, 100)
        hist, att = [], (attacks[k % len(attacks)] if rng.random() < 0.6 else None)
        at_i = int(rng.integers(3, per - 1))
        for i in range(per):
            dt = rng.uniform(0.5, 2.0) if i else 0.0
            t += dt
            pos = float(np.clip(pos + v * dt, 0, length))
            m = dict(sender=f"V{k:03d}", seq=i, pos_m=round(pos + rng.normal(0, 2), 1), speed_kmh=round(abs(v) * 3.6 + rng.normal(0, 3), 1),
                     t=round(t, 2), offset_m=round(rng.normal(0, 1.5), 1), attack="none")
            if att and i == at_i:
                m["attack"] = att
                if att == "teleport":
                    m["pos_m"] = round(float(np.clip(pos + rng.choice([-1, 1]) * rng.uniform(300, 800), 0, length)), 1)
                elif att == "speed_lie":
                    m["speed_kmh"] = round(abs(v) * 3.6 + rng.uniform(60, 90), 1)
                elif att == "replay":
                    old = hist[i - 2]
                    m.update(pos_m=old["pos_m"], speed_kmh=old["speed_kmh"], t=old["t"], offset_m=old["offset_m"])
                elif att == "ghost_offroad":
                    m["pos_m"] = round(length + rng.uniform(100, 600), 1)
                elif att == "stale":
                    m["t"] = round(t - rng.uniform(20, 60), 2)
            m["now"] = round(t + 0.3, 2)
            m["road_length_m"] = length
            m["expected_ok"] = m["attack"] == "none"
            rows.append(m)
            hist.append(m)
    return pd.DataFrame(rows)


def witness(rng, snaps=40, honest=25, length=8000.0, rsu_every=500.0):
    """Snapshots of honest vehicles + one ghost (claims a place it is not) + one Sybil transmitter with 3 identities.
    Witnesses = roadside units every rsu_every m + the honest vehicles; readings use 15 m distance noise."""
    from ghat.cot_plus import witness_readings
    rsu = [dict(wid=f"RSU{i}", pos=float(p), kind="rsu") for i, p in enumerate(np.arange(0, length + 1, rsu_every))]
    msgs, reads = [], []
    for k in range(snaps):
        pos = rng.uniform(200, length - 200, honest)
        cars = [dict(wid=f"T{k}V{i}", pos=float(p), kind="vehicle") for i, p in enumerate(pos)]
        out = [(f"T{k}V{i}", float(p), float(p), "none") for i, p in enumerate(pos)]
        g_true = rng.uniform(200, length - 200)
        g_claim = float(np.clip(g_true + rng.choice([-1, 1]) * rng.uniform(600, 2500), 100, length - 100))
        out.append((f"T{k}G", g_true, g_claim, "ghost"))
        s_true = rng.uniform(600, length - 600)
        for j, off in enumerate([0.0, rng.uniform(200, 500), -rng.uniform(200, 500)]):
            out.append((f"T{k}S{j}", s_true, float(s_true + off), "sybil"))
        for mid, true, claim, att in out:
            wit = rsu + [c for c in cars if c["wid"] != mid]
            msgs.append(dict(msg_id=mid, snapshot=k, true_pos=round(true, 1), claim_pos=round(claim, 1), attack=att,
                             expected_ok=att == "none"))
            for r in witness_readings(true, wit, rng):
                reads.append(dict(msg_id=mid, wid=r["wid"], kind=r["kind"], pos=round(r["pos"], 1), heard=r["heard"],
                                  measured_m=None if r["measured_m"] is None else round(r["measured_m"], 1)))
    return pd.DataFrame(msgs), pd.DataFrame(reads)


def weather():
    return pd.DataFrame([
        dict(case="no data", precip_mm=np.nan, visibility_m=np.nan, expect_friction=0.38, expect_cap=np.nan),
        dict(case="dry clear", precip_mm=0.0, visibility_m=20000, expect_friction=0.38, expect_cap=np.nan),
        dict(case="light rain", precip_mm=1.5, visibility_m=8000, expect_friction=None, expect_cap=np.nan),
        dict(case="heavy rain", precip_mm=12.0, visibility_m=3000, expect_friction=None, expect_cap=np.nan),
        dict(case="fog", precip_mm=0.0, visibility_m=80, expect_friction=0.38, expect_cap=80.0),
    ])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    road()
    s, v = scenarios(rng)
    s.to_csv(OUT / "pseudo_scenarios.csv", index=False)
    v.to_csv(OUT / "pseudo_vehicles.csv", index=False)
    messages(rng).to_csv(OUT / "pseudo_v2v_messages.csv", index=False)
    meetings(rng).to_csv(OUT / "pseudo_meetings.csv", index=False)
    weather().to_csv(OUT / "pseudo_weather.csv", index=False)
    tracks(np.random.default_rng(77)).to_csv(OUT / "pseudo_v2v_tracks.csv", index=False)
    wm, wr = witness(np.random.default_rng(91))
    wm.to_csv(OUT / "pseudo_v2v_witness.csv", index=False)
    claim = wr.msg_id.map(dict(zip(wm.msg_id, wm.claim_pos)))
    wr[wr.heard | ((wr.pos - claim).abs() <= 300)].to_csv(OUT / "pseudo_v2v_witness_readings.csv", index=False)
    print(f"{len(s)} scenarios, {len(v)} scheduled vehicles (+ random traffic), 300 radio messages, 400 give-way situations -> {OUT}")


if __name__ == "__main__":
    main()
