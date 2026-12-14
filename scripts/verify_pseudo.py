"""Cross-verify every implemented feature on the PSEUDO dataset (data/pseudo/, made by make_pseudo_dataset.py).

    python scripts/verify_pseudo.py

Each check is HARD (must hold by design; a failure means a bug) or TREND (what we expect to see on average;
reported honestly, not forced). Writes outputs/pseudo_verification/{checks.csv, scenario_results.csv, report.md}.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ghat import anim  # noqa: E402
from ghat.alerts import alerts, driver_warnings  # noqa: E402
from ghat.cot import check_chain, check_diversion_chain, chain_from_rule, cot_decide, diversion_chain, parse_decision, trust_track  # noqa: E402
from ghat.explain import decide, explain, paraphrase, trust_check, validate  # noqa: E402
from ghat import cot_plus as CP  # noqa: E402
from ghat import fuel as fuelmod  # noqa: E402
from ghat.pullouts import irc_pullouts  # noqa: E402
from ghat.sim import Sim, SimParams  # noqa: E402
from ghat.sim_road import load_road  # noqa: E402
from ghat.weather import weather_to_params  # noqa: E402

DATA, RD = ROOT / "data" / "pseudo", ROOT / "outputs" / "pseudo_ghat_v30"
OUT = ROOT / "outputs" / "pseudo_verification"
CHECKS = []


def check(feature, name, ok, detail, kind="HARD"):
    CHECKS.append(dict(feature=feature, check=name, kind=kind, result="PASS" if ok else ("FAIL" if kind == "HARD" else "NOT SEEN"),
                       detail=detail))
    print(f"[{CHECKS[-1]['result']:8}] {feature}: {name} -- {detail}")


def nz(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


# ------------------------------------------------------------------ road pipeline
def road_checks(road, po, hp, truth):
    t = truth["hairpin_truth_s"]
    det = list(zip(hp.s_start_m, hp.s_end_m))
    hit = [any(a - 60 <= (x + y) / 2 <= b + 60 for a, b in det) for x, y in t]
    good = [any(x - 60 <= (a + b) / 2 <= y + 60 for x, y in t) for a, b in det]
    check("1 Road analysis", "hairpins found (recall)", all(hit), f"{sum(hit)}/{len(t)} built-in hairpins detected")
    check("1 Road analysis", "no false hairpins (precision)", np.mean(good) >= 0.9 if good else False,
          f"{sum(good)}/{len(det)} detections match a built-in hairpin")
    blind_at = [bool(road.blind[road.idx((x + y) / 2)]) for x, y in t]
    check("1 Road analysis", "every hairpin is marked blind", all(blind_at), f"{sum(blind_at)}/{len(t)} hairpins blind")
    if truth.get("crest_s"):
        c = float(truth["crest_s"])
        near = road.blind[road.idx(np.arange(max(0, c - 60), min(road.length, c + 60), 5.0))]
        check("1 Road analysis", "crest hides oncoming traffic", bool(near.any()), f"blind within 60 m of crest at {c:.0f} m", "TREND")
    mids = np.sort(po.s_mid_m.to_numpy())
    gaps = np.diff(mids)
    check("2 Pull-outs", "pull-outs at least 300 m apart", bool((gaps >= 299.9).all()), f"min gap {gaps.min():.0f} m over {len(po)} pull-outs")
    i = road.idx(po.s_mid_m.to_numpy())
    clear = (road.curvature[i] < 1 / 150 + 1e-9) & (np.minimum(road.vis_fwd[i], road.vis_bwd[i]) > road.required[i])
    check("2 Pull-outs", "pull-outs only on gentle, clear road", bool(clear.all()), f"{int(clear.sum())}/{len(po)} on radius >= 150 m with clear sight")


# ------------------------------------------------------------------ simulation helpers
def run(road, po, hp, row, veh, up, record=False):
    pull = irc_pullouts(road, po, hp) if row.irc else po
    rsu = tuple(float(v) for v in (hp.s_start_m + hp.s_end_m) / 2) if row.mode == "v2v_rsu" else ()
    p = SimParams(mode=row.mode, priority=bool(row.priority), who_yields=row.who_yields, seed=int(row.seed),
                  duration_s=float(row.duration_s), arrival_rate_vph=float(row.arrival_rate_vph), rsu_s=rsu,
                  jam_limit_m=float(row.jam_limit_m), detour_s=float(row.detour_s), friction=float(row.friction),
                  vis_cap_m=None if pd.isna(row.vis_cap_m) else float(row.vis_cap_m), min_warn_m=float(row.min_warn_m),
                  queue_gap_m=float(row.queue_gap_m) if row.min_warn_m else 0.0, p_loss=float(row.p_loss), delay_s=float(row.delay_s))
    sched = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in veh.itertuples()] or None
    s = Sim(road, pull, p, schedule=sched)
    s.choices = []
    if s.priority is not None:                     # log every priority decision (keep-left check)
        orig = s.priority.choose

        def choose(sim, a, b):
            c = orig(sim, a, b)
            if c is not None:
                s.choices.append((c[0].dir, c[1].get("left_of"), bool(c[1]["end"])))
            return c
        s.priority.choose = choose
    if record:
        anim.attach(s)
    v, m, su = s.run()
    return s, v, m, su, pull


def invariants(s, v, su, L):
    bad = []
    pos = [p for _, _, _, p in s.track]
    if pos and (min(pos) < -60 or max(pos) > L + 60):
        bad.append("position off the road")
    done = v[v.state == "done"]
    if (done.t_exit < done.t_enter).any():
        bad.append("exit before entry")
    if su["vehicles_done"] != len(done):
        bad.append("summary count mismatch")
    occ = {}
    for p in s.po:
        if p["occ"] is not None and not p["end"]:
            occ.setdefault(p["occ"], 0)
            occ[p["occ"]] += 1
    if any(c > 1 for c in occ.values()):
        bad.append("vehicle holds two pull-outs")
    return bad


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = json.loads((DATA / "pseudo_road_truth.json").read_text())
    road = load_road(RD, verbose=False)
    po, hp = pd.read_csv(RD / "pullouts.csv"), pd.read_csv(RD / "hairpins.csv")
    z = road.df["z_m"].to_numpy()
    up = 1 if z[-1] >= z[0] else -1
    S, V = pd.read_csv(DATA / "pseudo_scenarios.csv"), pd.read_csv(DATA / "pseudo_vehicles.csv")
    road_checks(road, po, hp, truth)

    res, runs, inv_bad = [], {}, []
    for row in S.itertuples():
        rec = row.group.startswith(("A_pair_00", "A_pair_01", "B_", "C_jam_limit_1000"))
        s, v, m, su, pull = run(road, po, hp, row, V[V.scenario_id == row.scenario_id], up, record=rec)
        al = alerts(m, v, s.diversions, s.p.jam_limit_m)
        runs[row.scenario_id] = (row, s, v, m, su, al, pull)
        b = invariants(s, v, su, road.length)
        inv_bad += [(row.scenario_id, x) for x in b]
        res.append(dict(scenario_id=row.scenario_id, group=row.group, mode=row.mode, vehicles=len(v), done=su["vehicles_done"],
                        meetings=su["meetings"], near_misses=su["near_misses"], collisions=su["collisions"],
                        deadlocks=su["deadlocks"], diverted=su["diverted"], mean_wait_s=su["mean_wait_s"],
                        alerts=len(al), driver_warnings=len(driver_warnings(m, v)) if len(m) else 0))
    R = pd.DataFrame(res)
    R.to_csv(OUT / "scenario_results.csv", index=False)
    check("0 Simulator", "basic rules hold in every run", not inv_bad,
          f"{len(S)} scenarios, {int(R.vehicles.sum())} vehicles; problems: {inv_bad[:3] or 'none'}")

    # 3 warning systems (group A, paired)
    A = R[R.group.str.startswith("A_")]
    by = A.groupby("mode")[["collisions", "near_misses"]].sum()
    check("3 Warning systems", "V2V + roadside units: no more collisions than no warning",
          by.loc["v2v_rsu", "collisions"] <= by.loc["no_warning", "collisions"],
          f"collisions over 15 pairs: " + ", ".join(f"{k} {int(x)}" for k, x in by.collisions.items()))
    pair = A.pivot_table(index="group", columns="mode", values="collisions")
    worse = int((pair["v2v_rsu"] > pair["no_warning"]).sum())
    check("3 Warning systems", "no single pair is worse with V2V + roadside units", worse == 0, f"{worse} of {len(pair)} pairs worse", "TREND")
    warned = [bool(x) for sid in A[A["mode"].str.startswith("v2v")].scenario_id for x in runs[sid][3].get("warned_before", [])]
    check("3 Warning systems", "meetings in V2V modes are warned before contact", np.mean(warned) >= 0.9 if warned else False,
          f"{sum(warned)}/{len(warned)} V2V meetings warned", "TREND")
    nw = [sid for sid in A[A["mode"].isin(["no_warning", "cautious"])].scenario_id]
    check("3 Warning systems", "no radio warnings in non-radio modes",
          all(not runs[s][3].get("warned_before", pd.Series(dtype=bool)).any() for s in nw), f"{len(nw)} runs checked")

    # 4 alerts
    ok = all(sum(a["kind"] == "collision" for a in runs[sid][5]) == runs[sid][4]["collisions"] for sid in runs)
    check("4 Alerts", "one COLLISION alert per collision", ok, f"{int(R.collisions.sum())} collisions in all runs")
    dw = [runs[sid][3] for sid in A[A["mode"].str.startswith("v2v")].scenario_id]
    check("4 Alerts", "V2V runs with meetings produce driver warnings",
          all(len(driver_warnings(m, runs[sid][2])) > 0 for sid, m in zip(A[A["mode"].str.startswith("v2v")].scenario_id, dw) if len(m)),
          "COLLISION MAY OCCUR IN x m messages present", "TREND")

    # 5 priority: ambulance
    Bs = [sid for sid in R[R.group.str.startswith("B_")].scenario_id]
    amb_y, tot = 0, 0
    for sid in Bs:
        _, s, v, m, *_ = runs[sid]
        t = dict(zip(v.vid, v.vtype))
        for y in m.get("yielder", []):
            if nz(y) and y >= 0:
                tot += 1
                amb_y += t.get(int(y)) == "ambulance"
    check("5 Who gives way", "ambulance does not give way (priority rules on)", amb_y == 0,
          f"{amb_y} of {tot} give-way decisions made the ambulance yield", "TREND")

    # 6 jam limit + diversion
    C = {float(runs[sid][0].jam_limit_m): runs[sid] for sid in R[R.group.str.startswith("C_")].scenario_id}
    check("6 Diversion", "jam limit 0 turns diversions off", C[0.0][4]["diverted"] == 0, f"{C[0.0][4]['diverted']} diverted")
    all_div = [(lim, d) for lim, r in C.items() for d in r[1].diversions]
    check("6 Diversion", "every diverted vehicle was beyond the limit", all(d["jam_m"] > lim for lim, d in all_div),
          f"{len(all_div)} diversions checked")
    ent = all(r[2][r[2].state == "diverted"].t_enter.isna().all() for r in C.values())
    check("6 Diversion", "diverted vehicles never enter the ghat", ent, "t_enter empty for all diverted")
    wok = all(((r[2][r[2].state == "diverted"].wait_s - (r[2][r[2].state == "diverted"].t_divert - r[2][r[2].state == "diverted"].t_arrive)
                - r[1].p.detour_s).abs() < 1e-6).all() for r in C.values())
    check("6 Diversion", "wait = time at entrance + detour", wok, "detour 900 s added")
    counts = [C[k][4]["diverted"] for k in sorted(C)]
    nonzero = [c for c in counts[1:]]
    check("6 Diversion", "smaller limit never diverts fewer vehicles", all(a >= b for a, b in zip(nonzero, nonzero[1:])),
          "diverted by limit " + ", ".join(f"{int(k)} m: {C[k][4]['diverted']}" for k in sorted(C)))
    check("6 Diversion", "a diversion alert appears whenever vehicles divert",
          all((sum(a["kind"] == "diversion" for a in r[5]) > 0) == (r[4]["diverted"] > 0) for r in C.values()), "alerts match")
    dch = [check_diversion_chain(diversion_chain(d, lim, C[lim][1].p.detour_s), d, lim, C[lim][1].p.detour_s)[0] for lim, d in all_div]
    check("6 Diversion", "every diversion has a checked reason (chain of thought)", all(dch) and len(dch) == len(all_div),
          f"{sum(dch)}/{len(dch)} reasoning chains use only the record's numbers and a true comparison")
    check("6 Diversion", "the limit actually triggers on this traffic", any(c > 0 for c in counts), f"{sum(counts)} diversions in total", "TREND")

    # 7 IRC
    D = R[R.group.str.startswith("D_")]
    irc_row = next(r for r in runs.values() if r[0].group.startswith("D_") and r[0].irc)
    pull = irc_row[6]
    per_km = len(pull) / road.length * 1000
    mids = np.sort(pull.s_mid_m.to_numpy())
    pts = np.concatenate([[0], mids, [road.length]])
    check("7 IRC:52 option", "at least 2 passing places per km", per_km >= 2 and np.diff(pts).max() <= 500.0 + 1e-6,
          f"{len(po)} -> {len(pull)} passing places ({per_km:.1f}/km, largest gap {np.diff(pts).max():.0f} m)")
    hp_mid = (hp.s_start_m + hp.s_end_m) / 2
    cov = [((pull.s_start_m - 20 <= h) & (pull.s_end_m + 20 >= h)).any() for h in hp_mid]
    check("7 IRC:52 option", "a passing place at every hairpin", all(cov), f"{sum(cov)}/{len(cov)} hairpins")
    w = D.groupby(D.scenario_id.map(lambda x: runs[x][0].irc))[["mean_wait_s", "deadlocks"]].mean()
    check("7 IRC:52 option", "more passing places: shorter average wait", w.loc[True, "mean_wait_s"] <= w.loc[False, "mean_wait_s"],
          f"wait {w.loc[False, 'mean_wait_s']:.0f} -> {w.loc[True, 'mean_wait_s']:.0f} s, deadlocks {w.loc[False, 'deadlocks']:.1f} -> {w.loc[True, 'deadlocks']:.1f} (3 seeds)", "TREND")

    # 8 weather
    W = pd.read_csv(DATA / "pseudo_weather.csv")
    wok = []
    for r in W.itertuples():
        wx = None if pd.isna(r.precip_mm) else {"precip_mm": r.precip_mm, "visibility_m": r.visibility_m}
        fr, cap, _ = weather_to_params(wx)
        good = (pd.isna(r.expect_friction) or abs(fr - r.expect_friction) < 1e-9) and \
               ((cap is None and pd.isna(r.expect_cap)) or (cap is not None and abs(cap - r.expect_cap) < 1e-9))
        if r.case == "light rain":
            good = good and fr < 0.38
        if r.case == "heavy rain":
            good = good and fr < weather_to_params({"precip_mm": 1.5, "visibility_m": 8000})[0]
        wok.append(good)
    check("8 Weather", "rain lowers grip, fog caps sight", all(wok), f"{sum(wok)}/{len(wok)} weather cases as expected")
    E = R[R.group.str.startswith("E_")].copy()
    E["wx"] = E.group.str.extract(r"E_weather_(.*)_seed")[0]
    e = E.groupby("wx")[["near_misses", "collisions"]].sum()
    risk = (e.near_misses + e.collisions)
    check("8 Weather", "wet / foggy road is not safer than dry", risk.get("heavy rain + fog", 0) >= risk.get("dry", 0),
          ", ".join(f"{k}: {int(x)} close calls+crashes" for k, x in risk.items()), "TREND")

    # 9 radio realism
    F = [runs[sid] for sid in R[R.group.str.startswith("F_")].scenario_id]
    arr = [tuple(zip(r[2].vtype, r[2].dir, r[2].t_arrive)) for r in F]
    check("9 Radio realism", "message loss/delay never changes the traffic itself", all(a == arr[0] for a in arr),
          f"{len(arr[0])} identical arrivals in {len(F)} runs")
    check("9 Radio realism", "no collisions even with 60% loss + 2 s delay",
          all(r[4]["collisions"] == 0 for r in F), ", ".join(f"{r[0].group[8:]}: {r[4]['collisions']}" for r in F), "TREND")

    # 10 keep left
    ch = [c for sid in R[R.group.str.startswith(("G_", "D_", "B_"))].scenario_id for c in runs[sid][1].choices if not c[2]]
    left = sum(1 for d, lo, _ in ch if lo == d)
    check("10 Keep left", "keep_left rule is active and reads pull-out sides", len(ch) > 0 and all(lo in (1, -1) for _, lo, _ in ch),
          f"{len(ch)} yields into pull-outs logged")
    check("10 Keep left", "most yields use a bay on the yielder's left", ch and left / len(ch) >= 0.5,
          f"{left}/{len(ch)} ({100 * left / max(1, len(ch)):.0f}%) on the left", "TREND")

    # 11 cartoon view
    same, pay = True, True
    for sid, r in runs.items():
        if not hasattr(r[1], "anim"):
            continue
        row = r[0]
        _, v2, m2, su2, _ = run(road, po, hp, row, V[V.scenario_id == sid], up, record=False)
        same &= su2 == r[4] and v2.equals(r[2])
        p = anim.payload(r[1], r[2], r[3], hairpins=hp)
        pay &= all(len(x["p"]) == len(x["s"]) == len(x["r"]) for x in p["veh"]) and len(p["div"]) == r[4]["diverted"]
        page = anim.html(p)
        json.loads(page.split("const D=")[1].split(", H=")[0])
    n_rec = sum(hasattr(r[1], "anim") for r in runs.values())
    check("11 Cartoon view", "recording the animation does not change results", same, f"{n_rec} runs re-run without recording, identical")
    check("11 Cartoon view", "animation data is complete and valid", pay, "positions/states aligned, diversions match, JSON valid")

    # 12 V2V message trust
    M = pd.read_csv(DATA / "pseudo_v2v_messages.csv")
    got = [trust_check({"pos_m": r.pos_m, "speed_kmh": r.speed_kmh, "t": r.t, "offset_m": r.offset_m},
                       {"length_m": r.road_length_m}, now=r.now)[0] for r in M.itertuples()]
    M["got_ok"] = got
    acc = (M.got_ok == M.expected_ok).mean()
    bad_in = int(((~M.expected_ok) & M.got_ok).sum())
    check("12 Message trust", "fake / broken radio messages rejected, good ones accepted", acc == 1.0,
          f"accuracy {100 * acc:.1f}% on {len(M)} messages; bad messages let through: {bad_in}")
    M.to_csv(OUT / "v2v_message_results.csv", index=False)

    # 12b message trust, step by step over each sender's sequence
    T = pd.read_csv(DATA / "pseudo_v2v_tracks.csv")
    chain_ok, base_ok = [], []
    for _, g in T.groupby("sender"):
        g = g.sort_values("seq")
        res_ = trust_track(g.to_dict("records"), road_length=float(g.road_length_m.iloc[0]))
        chain_ok += [r[0] for r in res_]
        base_ok += [trust_check(m, {"length_m": m["road_length_m"]}, now=m["now"])[0] for m in g.to_dict("records")]
    T = T.sort_values(["sender", "seq"]).assign(chain_ok=chain_ok, base_ok=base_ok)
    honest = T[T.attack == "none"]
    check("12 Message trust", "step-by-step check: no false alarms on honest messages", bool(honest.chain_ok.all()),
          f"{int((~honest.chain_ok).sum())} of {len(honest)} honest messages rejected")
    det = T[T.attack != "none"].groupby("attack").apply(lambda g: (~g.chain_ok).mean())
    check("12 Message trust", "step-by-step check catches every planted attack", bool((det == 1).all()),
          ", ".join(f"{k} {v * 100:.0f}%" for k, v in det.items()))
    bdet = T[T.attack != "none"].groupby("attack").apply(lambda g: (~g.base_ok).mean())
    check("12 Message trust", "the step-by-step check adds value over the single-message check",
          bool((det >= bdet).all() and (det > bdet).any()),
          "single-message check alone: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in bdet.items()), "TREND")
    T.to_csv(OUT / "v2v_track_results.csv", index=False)

    # 13b chain-of-thought pipeline with stand-in models (the real model runs in scripts/cot_experiment.py)
    MD = pd.read_csv(ROOT / "data" / "datasets" / "meetings.csv")
    MD = MD[MD.n_actions >= 2].sample(150, random_state=3).to_dict("records")
    same = all(cot_decide(r, lambda _p, r=r: chain_from_rule(r), k=3)["action"] == decide(r) for r in MD)
    check("13 Chain of thought", "a faithful reasoning chain is accepted and gives the rule's answer", same, f"{len(MD)} saved meetings, k=3")
    wrong_through, n_fb = 0, 0
    for r in MD:
        act = decide(r)
        other = "B" if act[0] == "A" else "A"
        bad = chain_from_rule(r).replace(f"so {act[0]} gives way", f"so {other} gives way").rsplit("DECISION:", 1)[0] + f"DECISION: {other}_behind"
        res_ = cot_decide(r, lambda _p: bad, k=3)
        wrong_through += res_["source"] == "ai"
        n_fb += res_["source"].startswith("rule")
    check("13 Chain of thought", "a reasoning chain with a wrong conclusion is never acted on", wrong_through == 0,
          f"{n_fb}/{len(MD)} fell back to rule v2, {wrong_through} wrong chains acted on")
    import itertools
    flip = itertools.cycle([0, 1, 2])
    dis = 0
    for r in MD[:50]:
        good = chain_from_rule(r)
        alt = [a_ for a_ in ("A_ahead", "A_behind", "B_ahead", "B_behind") if a_ != decide(r) and check_chain(
            good.rsplit("DECISION:", 1)[0] + f"DECISION: {a_}", r, a_)[0]]
        res_ = cot_decide(r, lambda _p: good if next(flip) == 0 else "no decision here", k=3)
        dis += res_["source"] == "rule: models disagree"
    check("13 Chain of thought", "when the chains disagree the system says unsure and uses rule v2", dis == 50,
          f"{dis}/50 cases with only 1 of 3 valid chains fell back to the rule")
    nums = cot_decide(MD[0], lambda _p: chain_from_rule(MD[0]).replace("The gap is", "The gap is 4321 m;"), k=1)
    check("13 Chain of thought", "a chain with an invented number is rejected", nums["source"] == "rule: no valid chain",
          "; ".join(nums["chains"][0]["problems"])[:80])

    # 13 decision, explanation, checker, AI fallback
    G = pd.read_csv(DATA / "pseudo_meetings.csv")
    feas_ok = exp_ok = rej_ok = amb_ok = True
    n_dec = n_amb = 0
    for r in G.to_dict("records"):
        act = decide(r)
        if act is None:
            feas_ok &= not any(r[f"feasible_{x}_{s}"] for x in "AB" for s in ("ahead", "behind"))
            continue
        n_dec += 1
        feas_ok &= bool(r[f"feasible_{act.split('_')[0]}_{act.split('_')[1]}"])
        steps = explain(r, act)
        exp_ok &= validate(steps, r, act)[0]
        other = "B" if act[0] == "A" else "A"
        rej_ok &= not validate(f"{other} gives way.", r, act)[0] and not validate(f"{act[0]} waits 9999 m away.", r, act)[0]
        types = {"A": r["a_type"], "B": r["b_type"]}
        if (types["A"] == "ambulance") != (types["B"] == "ambulance"):
            amb = "A" if types["A"] == "ambulance" else "B"
            non = "B" if amb == "A" else "A"
            if any(r[f"feasible_{non}_{s}"] for s in ("ahead", "behind")):
                n_amb += 1
                amb_ok &= act[0] == non
    check("13 Explanation", "decision is always physically possible", feas_ok, f"{n_dec} of {len(G)} situations decided")
    check("13 Explanation", "every explanation passes the checker", exp_ok, f"{n_dec} explanations validated")
    check("13 Explanation", "wrong explanations are rejected", rej_ok, f"{2 * n_dec} corrupted texts rejected")
    check("13 Explanation", "ambulance goes first whenever the other can yield", amb_ok, f"{n_amb} ambulance situations")
    r0 = next(r for r in G.to_dict("records") if decide(r))
    a0 = decide(r0)
    st0 = explain(r0, a0)
    good = " ".join(s["text"] for s in st0)

    def down(_):
        raise ConnectionError("no model")
    t1 = paraphrase(st0, r0, a0, llm=lambda _: good)[1] == "ai"
    t2 = paraphrase(st0, r0, a0, llm=lambda _: ("B" if a0[0] == "A" else "A") + " gives way.")[1] == "template"
    t3 = paraphrase(st0, r0, a0, llm=down)[1] == "template"
    check("13 Explanation", "AI wording used only when it passes the check", t1 and t2 and t3,
          "good text shown; wrong text and no model fall back to the template")

    # 14 fuel and nearby places (add-on; must never change results)
    jam = next(r for r in runs.values() if r[0].group == "C_jam_limit_1000")
    row = jam[0]
    s2, v2, m2, su2, _ = run(road, po, hp, row, V[V.scenario_id == row.scenario_id], up, record=False)
    s3 = Sim(road, jam[6], s2.p, schedule=[(r.arrival_s, up if r.direction == "UP" else -up, r.vtype)
                                           for r in V[V.scenario_id == row.scenario_id].itertuples()])
    fuelmod.attach(s3, start_pct={i: 0.5 for i in range(0, 60, 5)}, low_share=0.3)   # every 5th vehicle nearly empty
    v3, m3, su3 = s3.run()
    check("14 Fuel", "tracking fuel does not change the results", su3 == su2 and v3.equals(v2), "same scenario with and without fuel tracking")
    fm = s3.fuel_model
    ok_entry, ok_bal, n_entry = True, True, 0
    warned = {n["vid"] for n in s3.fuel_notices if n["kind"] == "fuel_entry"}
    for vid, f in s3.fuel.items():
        veh_ = next(w for w in s3.vehicles if w.vid == vid)
        start_pos = 0.0 if f["dir"] == 1 else road.length
        short = f["start_l"] < fm.need_to_end(f["vtype"], f["dir"], start_pos) * fuelmod.RESERVE
        ok_entry &= short == (vid in warned)
        n_entry += short
        ok_bal &= abs(f["start_l"] - f["up_l"] - f["down_l"] - f["idle_l"] - f["left_l"]) < 1e-6
    check("14 Fuel", "refuel warning exactly for vehicles that cannot finish the ghat", ok_entry and n_entry > 0,
          f"{n_entry} of {len(s3.fuel)} vehicles short of fuel, all warned, none wrongly")
    check("14 Fuel", "fuel balance: start = used + left for every vehicle", ok_bal, f"{len(s3.fuel)} vehicles")
    check("14 Fuel", "climbing uses more fuel than descending (same type, same road)",
          fm.need_to_end("car", up, 0.0 if up == 1 else road.length) > fm.need_to_end("car", -up, road.length if up == 1 else 0.0),
          f"car climb {fm.need_to_end('car', up, 0.0 if up == 1 else road.length):.2f} L vs descent "
          f"{fm.need_to_end('car', -up, road.length if up == 1 else 0.0):.2f} L")

    # 15 more chain of thought: incident causes + replay, entry advice, witnesses, why-not
    nwr = [sid for sid in R[R.group.str.startswith("A_") & (R["mode"] == "no_warning")].scenario_id]
    n_inc, ok_inc, same_replay = 0, True, True
    for sid in nwr:
        row_, s_, v_, *_ = runs[sid]
        sched = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in V[V.scenario_id == sid].itertuples()]
        for a_, b_, k_ in CP.incidents(s_):
            if k_ == "deadlock":
                continue
            cf = CP.replay(road, po, hp, s_.p, sched, "v2x")
            st_, _ = CP.incident_chain(s_, a_, b_, cf, "v2x")
            ok_inc &= CP.check_incident_chain(st_, s_, a_, b_, cf)[0]
            n_inc += 1
            twin = runs[R[(R.group == row_.group) & (R["mode"] == "v2v_rsu")].scenario_id.iloc[0]][1]
            r1, r2 = cf.meetings.get((min(a_, b_), max(a_, b_))), twin.meetings.get((min(a_, b_), max(a_, b_)))
            same_replay &= CP._outcome(r1) == CP._outcome(r2)
    check("15 More chain of thought", "every crash / close-call cause chain passes its checker", ok_inc and n_inc > 0,
          f"{n_inc} incidents in no-warning runs, each with a V2X replay")
    check("15 More chain of thought", "the replay is the real simulation (same outcome as the V2X run)", same_replay and n_inc > 0,
          f"{n_inc} replays match the scenario's own V2V + roadside-unit run")
    dsim = jam[1]
    dl = [(a_, b_) for a_, b_, k_ in CP.incidents(dsim) if k_ == "deadlock"][:8]
    cfi = CP.replay(road, po, hp, dsim.p, [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype)
                                           for r in V[V.scenario_id == jam[0].scenario_id].itertuples()], "irc")
    okd = all(CP.check_incident_chain(CP.incident_chain(dsim, a_, b_, cfi, "irc")[0], dsim, a_, b_, cfi)[0] for a_, b_ in dl)
    check("15 More chain of thought", "every deadlock cause chain (with IRC:52 replay) passes its checker", okd and len(dl) > 0,
          f"{len(dl)} deadlocks checked")
    s4 = Sim(road, jam[6], s2.p, schedule=[(r.arrival_s, up if r.direction == "UP" else -up, r.vtype)
                                           for r in V[V.scenario_id == row.scenario_id].itertuples()])
    fuelmod.attach(s4, start_pct={i: 0.5 for i in range(0, 60, 5)}, low_share=0.3)
    CP.attach_entry(s4)
    v4, _, _ = s4.run()
    et = CP.entry_table(s4, v4)
    div_ids = set(v4[v4.state == "diverted"].vid)
    adv = {e["vid"]: e["decision"] for e in s4.entry}
    ok_div = all(adv.get(i) in ("TAKE THE OTHER ROUTE", "REFUEL FIRST") for i in div_ids) and \
        all(i in div_ids for i, d_ in adv.items() if d_ == "TAKE THE OTHER ROUTE")
    check("15 More chain of thought", "'take the other route' advice matches the vehicles really diverted", ok_div and len(adv) == len(v4),
          f"{len(adv)} vehicles advised; {sum(d_ == 'TAKE THE OTHER ROUTE' for d_ in adv.values())} told to divert, {len(div_ids)} diverted")
    fu = {n["vid"] for n in s4.fuel_notices if n["kind"] == "fuel_entry"}
    check("15 More chain of thought", "'refuel first' advice exactly for the vehicles short of fuel",
          {i for i, d_ in adv.items() if d_ == "REFUEL FIRST"} == fu, f"{len(fu)} vehicles")
    WM, WR = pd.read_csv(DATA / "pseudo_v2v_witness.csv"), pd.read_csv(DATA / "pseudo_v2v_witness_readings.csv")
    rd = {m: g.to_dict("records") for m, g in WR.groupby("msg_id")}
    for r_ in rd.values():
        for x in r_:
            x["measured_m"] = None if pd.isna(x["measured_m"]) else x["measured_m"]
    res_ = {}
    for snap, g in WM.groupby("snapshot"):
        ms = [dict(id=m.msg_id, claim_pos=m.claim_pos, readings=rd.get(m.msg_id, [])) for m in g.itertuples()]
        syb = {i for ids, _, _ in CP.sybil_groups(ms) for i in ids}
        for m in ms:
            ok_, why_, _ = CP.corroborate(m["claim_pos"], m["readings"])
            res_[m["id"]] = (ok_, m["id"] in syb, why_)
    WM["corrob_ok"] = WM.msg_id.map(lambda i: res_[i][0])
    WM["sybil_flag"] = WM.msg_id.map(lambda i: res_[i][1])
    WM["accepted"] = WM.corrob_ok & ~WM.sybil_flag
    hon = WM[WM.attack == "none"]
    check("15 More chain of thought", "witness check: at least 97% of honest vehicles accepted", (~hon.accepted).mean() <= 0.03,
          f"{int((~hon.accepted).sum())} of {len(hon)} honest messages rejected (limit of 1-D ranging: a vehicle within ~25 m "
          "of an attacker's transmitter cannot be told apart from it)", "TREND")
    det = WM[WM.attack != "none"].groupby("attack").accepted.apply(lambda x: (~x).mean())
    check("15 More chain of thought", "witness check catches at least 95% of ghosts and Sybil identities", bool((det >= 0.95).all()),
          ", ".join(f"{k} {v * 100:.1f}%" for k, v in det.items()) + " caught (a witness midway between the claim and the real "
          "transmitter measures the same distance either way)", "TREND")
    rej = [(m.claim_pos, rd.get(m.msg_id, [])) for m in WM[~WM.corrob_ok].itertuples()]
    check("15 More chain of thought", "every witness rejection is backed by the readings", all(
        (not any(r["heard"] for r in rr if abs(r["pos"] - c) <= CP.WIT_RANGE_M)) or
        sum(abs(r["measured_m"] - abs(r["pos"] - c)) <= CP.RANGE_TOL_M for r in rr if r["heard"] and abs(r["pos"] - c) <= CP.WIT_RANGE_M)
        < max(1, -(-sum(r["heard"] for r in rr if abs(r["pos"] - c) <= CP.WIT_RANGE_M) // 2)) for c, rr in rej),
        f"{len(rej)} rejections re-checked from the raw readings")
    syb_only = WM[(WM.attack == "sybil") & WM.corrob_ok]
    check("15 More chain of thought", "Sybil grouping catches identities that cross-checking alone would pass",
          len(syb_only) > 0 and syb_only.sybil_flag.mean() >= 0.9,
          f"{len(syb_only)} Sybil identities passed cross-checking (they claimed their real position); "
          f"grouping flagged {int(syb_only.sybil_flag.sum())} of them", "TREND")
    WM.to_csv(OUT / "v2v_witness_results.csv", index=False)
    wn = [CP.check_why_not(CP.why_not(r_), r_) for r_ in G.to_dict("records") if decide(r_)]
    check("15 More chain of thought", "'why not the other options' explanations pass the checker", all(o for o, _ in wn),
          f"{sum(o for o, _ in wn)}/{len(wn)} situations")

    # 16 road surface + weather speed, deadlock prevention, routing, voice (add-on; options default off)
    from dataclasses import replace as _rep
    from ghat import conditions as CD, prevent as PV, voice as VO
    sched0 = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in V[V.scenario_id == row.scenario_id].itertuples()]
    a16 = Sim(road, jam[6], s2.p, schedule=list(sched0)).run()[2]
    b16 = Sim(road, jam[6], _rep(s2.p, surface=(), safe_speed=False, lookahead=False, entry_turns=False, route_aware=False),
              schedule=list(sched0)).run()[2]
    check("16 Conditions & prevention", "with every new option off the results are unchanged", a16 == b16, "same jam scenario")
    L16 = road.length
    rough = ((0.30 * L16, 0.45 * L16, "gravel"), (0.60 * L16, 0.63 * L16, "mud"), (0.80 * L16, 0.85 * L16, "potholes"))
    bl16 = pd.read_csv(RD / "blindspots.csv")
    n_sc, ok_sc, mean_safe = 0, True, {}
    for fr, cap in [(0.38, None), (0.30, None), (0.25, 120.0), (0.25, 40.0)]:
        for surf in ((), rough):
            sm = Sim(road, po, SimParams(friction=fr, vis_cap_m=cap, surface=surf))
            ct = CD.conditions_table(sm, bl16, max_n=0)
            n_sc += len(ct)
            ok_sc &= bool(ct.checked.all())
            mean_safe[(fr, cap, bool(surf))] = float(ct.safe_kmh.mean())
    check("16 Conditions & prevention", "every safe-speed chain passes its checker (4 weathers x with/without rough road)",
          ok_sc and n_sc > 0, f"{n_sc} chains")
    check("16 Conditions & prevention", "worse weather and rough road give lower safe speeds",
          mean_safe[(0.25, 40.0, True)] < mean_safe[(0.30, None, True)] < mean_safe[(0.38, None, True)] <= mean_safe[(0.38, None, False)],
          "mean safe speed (km/h): " + ", ".join(f"{k[0]:.2f}/{k[1] or '-'}/{'rough' if k[2] else 'paved'} {v:.1f}" for k, v in mean_safe.items()))
    pv_rows, ok_hold, ok_route, n_hold, n_route = [], True, True, 0, 0
    voice_lines = []
    for sid in R[(R["mode"] == "v2v_rsu")].scenario_id:
        row_, *_r, pull_ = runs[sid]
        sch_ = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in V[V.scenario_id == sid].itertuples()] or None
        base = runs[sid][1].p
        s_on = Sim(road, pull_, _rep(base, entry_turns=True, lookahead=True, route_aware=True), schedule=sch_)
        v_on, m_on, su_on = s_on.run()
        pv_rows.append(dict(sid=sid, dl_off=runs[sid][4]["deadlocks"], dl_on=su_on["deadlocks"],
                            col_off=runs[sid][4]["collisions"], col_on=su_on["collisions"]))
        for e in s_on.lookahead_log:
            n_hold += 1
            ok_hold &= PV.check_hold_chain(PV.hold_chain(s_on, e), s_on, e)[0]
        for r_ in s_on.route_log:
            n_route += 1
            ok_route &= PV.check_route_chain(PV.route_chain(s_on, r_), r_)[0] and r_["other_s"] < r_["ghat_s"]
        voice_lines += VO.lines_from(driver_warnings(m_on, v_on), [], None,
                                     [(e["t"], PV.hold_chain(s_on, e)[-1]) for e in s_on.lookahead_log],
                                     [(r_, " ".join(PV.route_chain(s_on, r_))) for r_ in s_on.route_log], max_n=0)
    s_rt = Sim(road, jam[6], _rep(s2.p, entry_turns=True, lookahead=True, route_aware=True), schedule=list(sched0))
    s_rt.p = _rep(s_rt.p, alt_route_s=s_rt.free_s[("car", up)] + 120.0)        # other route only 2 min longer (assumed)
    s_rt.run()
    for r_ in s_rt.route_log:
        n_route += 1
        ok_route &= PV.check_route_chain(PV.route_chain(s_rt, r_), r_)[0] and r_["other_s"] < r_["ghat_s"]
    P16 = pd.DataFrame(pv_rows)
    P16.to_csv(OUT / "prevention_results.csv", index=False)
    check("16 Conditions & prevention", "fair turns + look-ahead: no deadlock in any v2v_rsu scenario", int(P16.dl_on.sum()) == 0,
          f"{len(P16)} scenarios: deadlocks {int(P16.dl_off.sum())} without -> {int(P16.dl_on.sum())} with")
    check("16 Conditions & prevention", "prevention adds no collisions", int(P16.col_on.sum()) <= int(P16.col_off.sum()),
          f"collisions {int(P16.col_off.sum())} without -> {int(P16.col_on.sum())} with")
    check("16 Conditions & prevention", "every look-ahead / entry-turn decision passes its checker", ok_hold and n_hold > 0,
          f"{n_hold} decisions")
    check("16 Conditions & prevention", "every route diversion is faster and its sums check", ok_route and n_route > 0,
          f"{n_route} route diversions")
    check("16 Conditions & prevention", "every spoken voice line uses only numbers from its alert and is short",
          all(x[3] for x in voice_lines) and len(voice_lines) > 0, f"{len(voice_lines)} lines")
    fog = [sid for sid in R[R.group.str.contains("heavy rain") & (R["mode"] == "no_warning")].scenario_id]
    fog = fog or [sid for sid in R[R.group.str.startswith("E_")].scenario_id]
    c_off = sum(runs[sid][4]["collisions"] for sid in fog)
    c_on = 0
    for sid in fog:
        sch_ = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in V[V.scenario_id == sid].itertuples()] or None
        c_on += Sim(road, runs[sid][6], _rep(runs[sid][1].p, safe_speed=True), schedule=sch_).run()[2]["collisions"]
    check("16 Conditions & prevention", "driving to the conditions does not add collisions in bad weather", c_on <= c_off,
          f"{len(fog)} weather scenarios: collisions {c_off} -> {c_on}", "TREND")

    # 17 ambulance priority (add-on; off by default), with extreme cases
    UPd = up
    ext = {
        "back of a slow queue": [(i * 3.0, UPd, ["truck", "bus"][i % 2]) for i in range(10)] + [(35.0, UPd, "ambulance")],
        "behind convoy, oncoming convoy": [(i * 5.0, UPd, ["truck", "bus", "car"][i % 3]) for i in range(6)] + [(35.0, UPd, "ambulance")]
                                          + [(i * 5.0, -UPd, ["truck", "bus", "car"][i % 3]) for i in range(6)],
        "two ambulances face to face": [(i * 6.0, UPd, "truck") for i in range(4)] + [(30.0, UPd, "ambulance")]
                                       + [(i * 6.0, -UPd, "bus") for i in range(4)] + [(30.0, -UPd, "ambulance")],
        "back of a busy entrance queue": [(i * 8.0, -UPd, ["truck", "bus"][i % 2]) for i in range(5)]
                                         + [(60.0 + i, UPd, ["car", "truck", "bus"][i % 3]) for i in range(10)] + [(75.0, UPd, "ambulance")],
        "downhill behind 10 vehicles": [(i * 4.0, -UPd, ["bus", "truck"][i % 2]) for i in range(10)] + [(45.0, -UPd, "ambulance")],
    }
    rsu17 = tuple(float(v) for v in (hp.s_start_m + hp.s_end_m) / 2)
    a_rows, ok_ch, n_ch, ok_vo = [], True, 0, True
    for nm_, sch_ in ext.items():
        for lab_, kw_ in (("off", {}), ("on", dict(ambulance_priority=True, entry_turns=True, lookahead=True))):
            p17 = SimParams(mode="v2v_rsu", rsu_s=rsu17, min_warn_m=200.0, queue_gap_m=200.0, duration_s=4800, **kw_)
            s17 = Sim(road, po, p17, schedule=list(sch_))
            v17, _, su17 = s17.run()
            am = v17[v17.vtype == "ambulance"]
            trip = [float(r.t_exit - r.t_arrive) if r.state == "done" else float("inf") for r in am.itertuples()]
            a_rows.append(dict(case=nm_, setting=lab_, amb_trip_s=trip, collisions=su17["collisions"], deadlocks=su17["deadlocks"]))
            for e in s17.amb_log:
                st_ = PV.amb_chain(s17, e)
                n_ch += 1
                ok_ch &= PV.check_amb_chain(st_, s17, e)[0]
                ok_vo &= VO.lines_from(amb=[(e["t"], " ".join(st_))], max_n=0)[0][3]
    A17 = pd.DataFrame(a_rows)
    A17.to_csv(OUT / "ambulance_results.csv", index=False)
    on17, off17 = A17[A17.setting == "on"].reset_index(drop=True), A17[A17.setting == "off"].reset_index(drop=True)
    check("17 Ambulance priority", "no collisions and no deadlocks in any extreme case", int(on17.collisions.sum()) == 0 and int(on17.deadlocks.sum()) == 0,
          f"{len(on17)} cases: collisions {int(on17.collisions.sum())}, deadlocks {int(on17.deadlocks.sum())} (without: "
          f"{int(off17.collisions.sum())} / {int(off17.deadlocks.sum())})")
    check("17 Ambulance priority", "every ambulance reaches the end of the ghat", all(x < float("inf") for t_ in on17.amb_trip_s for x in t_),
          f"{sum(len(t_) for t_ in on17.amb_trip_s)} ambulances")
    faster = sum(min(a_) < min(b_) for a_, b_ in zip(on17.amb_trip_s, off17.amb_trip_s))
    check("17 Ambulance priority", "the first ambulance is faster than without priority", faster >= len(on17) - 1,
          "; ".join(f"{c}: {min(b_):.0f} -> {min(a_):.0f} s" for c, a_, b_ in zip(on17.case, on17.amb_trip_s, off17.amb_trip_s)), "TREND")
    check("17 Ambulance priority", "every ambulance instruction passes its checker and its voice line", ok_ch and ok_vo and n_ch > 0,
          f"{n_ch} instructions")
    amb_sids = [sid for sid in R[R.group.str.startswith("B_")].scenario_id]
    c_b, c_a = 0, 0
    for sid in amb_sids:
        sch_ = [(r.arrival_s, up if r.direction == "UP" else -up, r.vtype) for r in V[V.scenario_id == sid].itertuples()] or None
        c_b += runs[sid][4]["collisions"]
        c_a += Sim(road, runs[sid][6], _rep(runs[sid][1].p, ambulance_priority=True), schedule=sch_).run()[2]["collisions"]
    check("17 Ambulance priority", "the pseudo ambulance scenarios get no extra collisions", c_a <= c_b,
          f"{len(amb_sids)} scenarios: collisions {c_b} -> {c_a}")

    Cdf = pd.DataFrame(CHECKS)
    Cdf.to_csv(OUT / "checks.csv", index=False)
    hard = Cdf[Cdf.kind == "HARD"]
    trend = Cdf[Cdf.kind == "TREND"]
    lines = ["# Cross-verification on the pseudo dataset", "",
             "PSEUDO data: a made-up road and made-up traffic built by `scripts/make_pseudo_dataset.py` (fixed seeds).",
             "It tests that the code behaves as designed. It says nothing about real traffic.",
             "Planted-bug test: run scripts/mutation_test_pseudo.py (results in mutation_test.md).", "",
             f"**HARD checks (must hold): {int((hard.result == 'PASS').sum())}/{len(hard)} passed.**  ",
             f"**TREND checks (expected on average): {int((trend.result == 'PASS').sum())}/{len(trend)} seen.**", "",
             f"Dataset: {len(S)} scenarios, {int(R.vehicles.sum())} simulated vehicles, {len(M)} radio messages, {len(G)} give-way situations, "
             f"{len(W)} weather readings, {len(T)} messages in {T.sender.nunique()} message sequences; road {road.length / 1000:.2f} km with {len(truth['hairpin_truth_s'])} built-in hairpins.", "",
             "| # | Feature | Check | Type | Result | Detail |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(CHECKS, 1):
        lines.append(f"| {i} | {c['feature']} | {c['check']} | {c['kind']} | {c['result']} | {c['detail']} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nHARD {int((hard.result == 'PASS').sum())}/{len(hard)} passed; TREND {int((trend.result == 'PASS').sum())}/{len(trend)} seen -> {OUT}")
    return 0 if (hard.result == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
