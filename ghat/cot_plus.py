"""More chain-of-thought (CoT) features. Every chain is built from recorded facts and CHECKED. Optional add-on.

1. incident_chain()   why a collision / close call / deadlock happened, step by step, plus a COUNTERFACTUAL REPLAY:
                      the same vehicles and seed are simulated again with V2V + roadside units (collisions, close calls)
                      or with IRC:52 passing places (deadlocks), and the chain reports what the replay really did.
                      check_incident_chain() verifies every number and comparison against the records.
2. attach_entry()     "Should I enter the ghat now?" for every arriving vehicle: fuel, jam / diversion, stand-off,
                      oncoming traffic and weather, step by step -> REFUEL FIRST / TAKE THE OTHER ROUTE / WAIT / ENTER
                      SLOWLY / ENTER. Advisory only: the simulation is not changed. entry_table() adds what happened next.
3. corroborate() / sybil_groups()   cross-check a V2V message with other witnesses (roadside units, nearby vehicles):
                      did the ones that should hear it hear it, at a distance that matches the claim? Several identities
                      that come from one transmitter are flagged (Sybil). witness_readings() builds the readings.
4. why_not()          contrastive explanation: why each OTHER give-way option lost (or was impossible).
All numbers come from the simulator's records; nothing here changes simulation results.
"""
import math
import re
from dataclasses import replace

import numpy as np
import pandas as pd

from ghat.dataset import ACTIONS
from ghat.explain import _feasible, _frame, _rule, _times, decide, validate

_NUM = re.compile(r"\d+(?:\.\d+)?")


def _name(sim, vid):
    v = next((w for w in sim.vehicles if w.vid == vid), None)
    if v is None:
        return f"#{vid}"
    return f"{v.vtype.replace('_', '-')} #{vid} ({'uphill' if v.dir == sim.up_dir else 'downhill'})"


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# ---------------------------------------------------------------- 1. incidents + counterfactual replay
def replay(road, pullouts, hairpins, params, schedule, kind):
    """Run the same vehicles and seed again with one change. kind: "v2x" (V2V + roadside units at the hairpins,
    200 m warning target, relay) or "irc" (IRC:52 passing places). Returns the finished Sim."""
    from ghat.pullouts import irc_pullouts
    from ghat.sim import Sim
    po = pullouts
    if kind == "v2x":
        rsu = tuple(float(x) for x in (hairpins.s_start_m + hairpins.s_end_m) / 2) if hairpins is not None and len(hairpins) else ()
        params = replace(params, mode="v2v_rsu", rsu_s=rsu, min_warn_m=max(params.min_warn_m, 200.0),
                         queue_gap_m=max(params.queue_gap_m, 200.0))
    elif kind == "irc":
        po = irc_pullouts(road, pullouts, hairpins)
    else:
        raise ValueError(kind)
    s = Sim(road, po, params, schedule=list(schedule) if schedule else None)
    s.run()
    return s


def _outcome(rec):
    if rec is None:
        return "they did not meet face to face"
    if rec.get("collision"):
        return "collision"
    if rec.get("deadlock"):
        return "deadlock"
    if rec.get("near_miss"):
        return "close call"
    return "they stopped safely"


def incident_chain(sim, a, b, cf=None, cf_kind=None):
    """Steps (list of str) and facts (dict) for the meeting of vehicles a and b. cf = replayed Sim (optional)."""
    rec = sim.meetings[(min(a, b), max(a, b))]
    A, B = _name(sim, a), _name(sim, b)
    km = rec["s_m"] / 1000
    st = [f"{A} and {B} met near km {km:.2f}."]
    facts = {"km": f"{km:.2f}"}
    if rec.get("collision") or rec.get("near_miss"):
        gap, stop = rec["gap_m"], rec["stop_sum_m"]
        kmh = rec["closing_mps"] * 3.6
        st.append("The road there is blind: the hillside hides each vehicle from the other." if rec["blind"]
                  else "The road there is open: nothing hides the vehicles.")
        st.append(f"They first knew about each other {gap:.0f} m apart "
                  f"({'by a radio warning' if rec.get('warned_before') else 'by sight'}).")
        st.append(f"Closing at {kmh:.0f} km/h, together they needed {stop:.0f} m to stop.")
        if gap < stop:
            st.append(f"{gap:.0f} m is less than {stop:.0f} m, so they could not stop in time: {_outcome(rec)}.")
        else:
            tc, y = rec.get("t_contact"), rec.get("yielder")
            later = f" Contact came {tc - rec['t']:.0f} s after they first knew" if not _isnan(tc) else ""
            who = (f", while {_name(sim, int(y))} was giving way" if not _isnan(y) and y is not None and y >= 0 else "")
            st.append(f"{gap:.0f} m is more than {stop:.0f} m, so stopping was possible in theory, yet the result was a "
                      f"{_outcome(rec)}.{later}{who}{'.' if later else ''} This chain cannot name one cause for it.")
        facts.update(gap=gap, stop=stop, kmh=kmh)
    elif rec.get("deadlock") or not _isnan(rec.get("t_deadlock_warn")):
        y = rec.get("yielder")
        st.append("Nobody could pull in: no free, long-enough pull-out was reachable for either vehicle."
                  if _isnan(y) or y is None or y < 0 else
                  f"{_name(sim, int(y))} was chosen to give way, but could not clear the road in time.")
        st.append(f"After {sim.p.deadlock_warn_s:.0f} s face to face it became a deadlock warning"
                  + (f", and after {sim.p.deadlock_s:.0f} s a deadlock: they finally crept past each other."
                     if rec.get("deadlock") else "."))
        facts.update(warn=sim.p.deadlock_warn_s, dead=sim.p.deadlock_s)
    else:
        st.append(f"They met safely ({_outcome(rec)}).")
    if cf is not None:
        r2 = cf.meetings.get((min(a, b), max(a, b)))
        what = {"v2x": "V2V + roadside units", "irc": "IRC:52 passing places"}[cf_kind]
        if r2 is None:
            st.append(f"Replay with {what} (same vehicles, same seed): {_outcome(None)}.")
        elif cf_kind == "v2x" and r2.get("gap_m") is not None:
            st.append(f"Replay with {what} (same vehicles, same seed): they knew about each other {r2['gap_m']:.0f} m apart "
                      f"and needed {r2['stop_sum_m']:.0f} m to stop: {_outcome(r2)}.")
        else:
            st.append(f"Replay with {what} (same vehicles, same seed): {_outcome(r2)}.")
        facts["cf"] = r2
    return st, facts


def check_incident_chain(steps, sim, a, b, cf=None):
    """(ok, problems): every number is in the records (or the vehicles' ids / the deadlock timers), and the
    'less than' claim and the outcome words match the record."""
    rec = sim.meetings[(min(a, b), max(a, b))]
    allowed = {f"{rec['s_m'] / 1000:.2f}", str(a), str(b)}
    for r in (rec, (cf.meetings.get((min(a, b), max(a, b))) if cf is not None else None)):
        if r:
            allowed |= {f"{r['gap_m']:.0f}", f"{r['stop_sum_m']:.0f}", f"{r['closing_mps'] * 3.6:.0f}"}
            if not _isnan(r.get("yielder")) and r.get("yielder") is not None and r["yielder"] >= 0:
                allowed.add(str(int(r["yielder"])))
    allowed |= {f"{sim.p.deadlock_warn_s:.0f}", f"{sim.p.deadlock_s:.0f}", "2", "52"}   # "V2V", "IRC:52"
    if not _isnan(rec.get("t_contact")):
        allowed.add(f"{rec['t_contact'] - rec['t']:.0f}")
    text = " ".join(steps)
    probs = [f"number {n} not in the records" for n in _NUM.findall(text) if n not in allowed]
    if "is less than" in text and not rec["gap_m"] < rec["stop_sum_m"]:
        probs.append("says the gap was too short, but it was not")
    if "is more than" in text and not rec["gap_m"] >= rec["stop_sum_m"]:
        probs.append("says the gap was long enough, but it was not")
    if rec.get("collision") and "collision" not in steps[-1 if cf is None else -2]:
        probs.append("outcome word does not match the record")
    if cf is not None:
        r2 = cf.meetings.get((min(a, b), max(a, b)))
        if not steps[-1].rstrip(".").endswith(_outcome(r2)):
            probs.append("replay outcome does not match the replay")
    return not probs, probs


def incidents(sim):
    """(a, b, kind) for every collision, close call and deadlock (warning) in a run, most severe first."""
    out = []
    for (a, b), r in sim.meetings.items():
        if r.get("collision"):
            out.append((0, a, b, "collision"))
        elif r.get("deadlock") or not _isnan(r.get("t_deadlock_warn")):
            out.append((1, a, b, "deadlock"))
        elif r.get("near_miss"):
            out.append((2, a, b, "close call"))
    return [(a, b, k) for _, a, b, k in sorted(out)]


# ---------------------------------------------------------------- 2. should I enter now?
def attach_entry(sim, hold_m=200.0):
    """Record a checked enter / wait / divert recommendation for every vehicle when it arrives at the road end."""
    sim.entry = []
    orig = sim.step
    seen = set()
    reach_at_entry = {}
    orig_divert = sim._divert

    def divert():                       # note how far back each waiting vehicle would join the jam (as _divert does)
        reach_at_entry.clear()
        if sim.p.jam_limit_m and sim._standoff:
            for d_, (jam, at) in sim.jam_lengths().items():
                reach = jam
                for w in sim.queues[d_]:
                    reach += w.length + sim.p.jam_spacing_m
                    if reach <= sim.p.jam_limit_m:
                        reach_at_entry[w.vid] = (reach, at)
        orig_divert()
    sim._divert = divert

    def step():
        orig()
        lane = sim.lane()
        for v in sim.vehicles:
            if v.vid in seen or v.t_arrive < sim.t - sim.p.dt - 1e-9:    # only vehicles that arrived in this step
                continue
            seen.add(v.vid)
            steps, d = [], v.dir
            end = "bottom" if d == sim.up_dir else "top"
            f = getattr(sim, "fuel", {}).get(v.vid)
            decision, wait_s = None, None
            if f is not None:
                steps.append(f"Fuel: {f['left_l']:.2f} L in the tank.")
                if "entry" in f["flags"]:
                    decision = "REFUEL FIRST"
                    steps.append("That is not enough to finish this ghat with a reserve.")
            dv = next((x for x in sim.diversions if x["vid"] == v.vid), None)
            if decision == "REFUEL FIRST" and dv is not None:
                steps.append(f"Also, a stand-off at km {dv['standoff_m'] / 1000:.2f} has a jam that would put this vehicle "
                             f"{dv['jam_m'] / 1000:.2f} km behind it, more than the {sim.p.jam_limit_m / 1000:.2f} km limit: "
                             "after refuelling, take the other route.")
            if decision is None and dv is not None:
                steps.append(f"A stand-off at km {dv['standoff_m'] / 1000:.2f} has a jam that would put this vehicle "
                             f"{dv['jam_m'] / 1000:.2f} km behind it, more than the {sim.p.jam_limit_m / 1000:.2f} km limit.")
                decision = "TAKE THE OTHER ROUTE"
            rt = next((r for r in getattr(sim, "route_log", []) if r["vid"] == v.vid), None)
            if decision == "REFUEL FIRST" and rt is not None and dv is None:
                steps.append(f"Also, the other route ({rt['other_s']:.0f} s) is expected to be faster than this ghat "
                             f"({rt['ghat_s']:.0f} s with waiting): after refuelling, take the other route.")
            if decision is None and rt is not None:
                steps.append(f"Expected time through this ghat: {rt['ghat_s']:.0f} s (including {rt['wait_s']:.0f} s of "
                             f"waiting); the other route: {rt['other_s']:.0f} s, so take the other route.")
                decision = "TAKE THE OTHER ROUTE"
            hold = next((e for e in getattr(sim, "lookahead_log", []) if e["vid"] == v.vid and e["kind"] == "entry"
                         and e["t"] >= sim.t - sim.p.dt - 1e-9), None)
            if decision is None and hold is not None:
                steps.append(f"{hold['n_on']} oncoming vehicle(s) are on the one-lane road, so wait for your turn "
                             "(fair one-way turns)." if hold["n_on"] else
                             "Vehicles at the other end have waited longer, so it is their turn (fair one-way turns).")
                decision = "WAIT"
            if decision is None and v.vid in reach_at_entry:
                reach, at = reach_at_entry[v.vid]       # the same number the simulator's diversion check used
                steps.append(f"The road is blocked by a stand-off at km {at / 1000:.2f}; joining now puts this vehicle "
                             f"{reach / 1000:.2f} km behind it, within the {sim.p.jam_limit_m / 1000:.2f} km limit.")
                decision = "WAIT"
            if decision is None:
                onc = [(sim.gap(v, w), w) for w in lane if w.dir != d and sim.gap(v, w) >= 0]
                if onc:
                    g, w = min(onc, key=lambda x: x[0])
                    known = sim.knows(v, w, g)
                    steps.append(f"Nearest oncoming vehicle: {_name(sim, w.vid)}, {g:.0f} m away along the road, "
                                 f"{'known' if known else 'not yet known'} to this driver.")
                    if known and g <= hold_m:
                        wait_s = g / max(w.v, 1.0)
                        steps.append(f"It is within {hold_m:.0f} m, so wait until it has passed (about {wait_s:.0f} s).")
                        decision = "WAIT"
                else:
                    steps.append("No oncoming vehicle is on the road.")
            if decision is None:
                wet = sim.p.friction < 0.38 or sim.p.vis_cap_m is not None
                if wet:
                    steps.append(f"Grip is {sim.p.friction:.2f}" + (f" and sight is limited to {sim.p.vis_cap_m:.0f} m"
                                                                     if sim.p.vis_cap_m is not None else "") + ".")
                    decision = "ENTER SLOWLY"
                else:
                    decision = "ENTER"
            steps.append(f"Decision at the {end}: {decision}.")
            sim.entry.append(dict(t=round(sim.t, 1), vid=v.vid, decision=decision, wait_s=wait_s, steps=steps))
    sim.step = step
    return sim


def check_entry(sim, veh):
    """Check every entry advice: each 'x km ... more than / within the y km limit' comparison is true,
    'take the other route' (as the decision, or after refuelling) exactly for the vehicles the simulator diverted,
    and the last step names the decision."""
    probs = []
    div = {d["vid"] for d in getattr(sim, "diversions", [])}            # jam-limit diversions (known at arrival)
    arr = {e["vid"]: e["t"] for e in sim.entry}
    div |= {r["vid"] for r in getattr(sim, "route_log", [])
            if abs(r["t"] - arr.get(r["vid"], -1e9) + sim.p.dt) < 1e-6}    # route diversions in the arrival step
    for e in sim.entry:
        for t in e["steps"]:
            m = re.search(r"([0-9.]+) km behind it, (more than|within) the ([0-9.]+) km limit", t)
            if m:
                x, word, y = float(m.group(1)), m.group(2), float(m.group(3))
                if (word == "more than") != (x > y):
                    probs.append(f"vehicle {e['vid']}: says {x} km is {word} {y} km")
        told = e["decision"] == "TAKE THE OTHER ROUTE" or any("take the other route" in t for t in e["steps"])
        if told != (e["vid"] in div):
            probs.append(f"vehicle {e['vid']}: advice {e['decision']} but diverted={e['vid'] in div}")
        if not e["steps"][-1].endswith(e["decision"] + "."):
            probs.append(f"vehicle {e['vid']}: last step does not name the decision")
    return not probs, probs


def entry_table(sim, veh):
    """Recommendation + what actually happened (entered after how long, or diverted)."""
    rows = []
    v = veh.set_index("vid") if len(veh) else veh
    for e in getattr(sim, "entry", []):
        r = v.loc[e["vid"]]
        if r.state == "diverted":
            then = "diverted"
        elif pd.isna(r.t_enter):
            then = "had not entered when the run ended"
        else:
            then = f"entered after {r.t_enter - r.t_arrive:.0f} s"
        rows.append(dict(vehicle=_name(sim, e["vid"]), arrived_s=e["t"], decision=e["decision"],
                         reason=e["steps"][-2] if len(e["steps"]) > 1 else e["steps"][0], what_happened=then))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. witnesses: ghost and Sybil detection
WIT_RANGE_M, RANGE_TOL_M, SYBIL_M = 300.0, 60.0, 25.0


def witness_readings(true_pos, witnesses, rng=None, noise_m=15.0, radio_range=WIT_RANGE_M):
    """What each witness (dict wid, pos, kind) observes of a transmitter at true_pos: heard? measured distance."""
    out = []
    for w in witnesses:
        d = abs(w["pos"] - true_pos)
        heard = d <= radio_range
        m = d + (rng.normal(0, noise_m) if rng is not None else 0.0) if heard else None
        out.append(dict(wid=w["wid"], pos=w["pos"], kind=w["kind"], heard=heard, measured_m=None if m is None else max(0.0, m)))
    return out


def corroborate(claim_pos, readings, radio_range=WIT_RANGE_M, tol=RANGE_TOL_M):
    """(ok, reason, steps): do the witnesses that should hear a vehicle at claim_pos confirm it?"""
    exp = [r for r in readings if abs(r["pos"] - claim_pos) <= radio_range]
    heard = [r for r in exp if r["heard"]]
    n_rsu = sum(r["kind"] == "rsu" for r in exp)
    steps = [f"Witnesses that should hear a vehicle at km {claim_pos / 1000:.2f}: {len(exp)} "
             f"({n_rsu} roadside units, {len(exp) - n_rsu} vehicles)."]
    if not exp:
        steps.append("No witness covers that position, so the claim cannot be cross-checked; rely on the sender's own history.")
        return True, "unverified", steps
    steps.append(f"{len(heard)} of {len(exp)} heard it.")
    if not heard:
        steps.append("Nobody near the claimed position heard it: there is no vehicle there.")
        return False, "ghost vehicle", steps
    ok = [r for r in heard if abs(r["measured_m"] - abs(r["pos"] - claim_pos)) <= tol]
    steps.append(f"{len(ok)} of {len(heard)} measured distances match the claimed position (allowed {tol:.0f} m).")
    if len(ok) < max(1, math.ceil(len(heard) / 2)):
        steps.append("The signal comes from somewhere else: the position is false.")
        return False, "position does not match the witnesses", steps
    steps.append("The witnesses confirm the position.")
    return True, "ok", steps


def locate(readings):
    """Estimate where a transmitter really is from >= 2 witness distances (1-D road): best of the w +/- d candidates."""
    h = [r for r in readings if r["heard"]]
    if len(h) < 2:
        return None
    cands = [r["pos"] + s * r["measured_m"] for r in h for s in (-1, 1)]
    err = [sum(abs(abs(c - r["pos"]) - r["measured_m"]) for r in h) for c in cands]
    return float(cands[int(np.argmin(err))])


def sybil_groups(messages, tol=SYBIL_M):
    """messages: list of dict(id, claim_pos, readings). Identities whose signals come from the same place but claim
    different places are one transmitter with several identities. Returns list of (ids, est_pos, steps)."""
    est = [(m["id"], locate(m["readings"]), m["claim_pos"]) for m in messages]
    est = [e for e in est if e[1] is not None]
    est.sort(key=lambda e: e[1])
    groups, cur = [], []
    for e in est:
        if cur and e[1] - cur[-1][1] > tol:
            groups.append(cur)
            cur = []
        cur.append(e)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        claims = [c for _, _, c in g]
        p = float(np.mean([x for _, x, _ in g]))
        fakes = [i for i, _, c in g if abs(c - p) > 2 * tol]      # identities claiming somewhere the signal is not from
        if len(g) >= 2 and fakes:
            steps = [f"{len(g)} identities ({', '.join(str(i) for i, _, _ in g)}) are heard from the same place, about km {p / 1000:.2f}.",
                     f"But they claim places {(max(claims) - min(claims)):.0f} m apart.",
                     "One transmitter is pretending to be several vehicles (Sybil attack): ignore all of them."]
            out.append(([i for i, _, _ in g], p, steps))
    return out


# ---------------------------------------------------------------- 4. why not the other options?
def why_not(row):
    """For a give-way situation: list of dict(action, feasible, text) explaining why every OTHER option lost."""
    df = _frame([row])
    feas = dict(zip(ACTIONS, _feasible(df)[0]))
    t = dict(zip(ACTIONS, _times(df, _feasible(df))[0]))
    act, rule = decide(row), _rule(row)
    r = df.iloc[0]
    out = []
    if act is None:
        return out
    tag, side = act.split("_")
    for a in ACTIONS:
        if a == act:
            continue
        o_tag, o_side = a.split("_")
        if not feas[a]:
            out.append(dict(action=a, feasible=False, text=f"{o_tag} into the pull-out {o_side}: not possible "
                                                           f"(no free, long-enough pull-out that way)."))
            continue
        if o_tag != tag:
            if rule == "ambulance_first":
                why = f"the ambulance goes first, so {tag} gives way"
            elif rule == "only_option":
                why = f"only {tag} has a usable way out"
            else:
                why = "the uphill vehicle has priority (hard to restart on a grade), so B gives way"
        else:
            why = (f"the pull-out behind is used whenever reversing to it is possible ({t[act]:.0f} s)" if side == "behind"
                   else "the pull-out behind is not usable")
        out.append(dict(action=a, feasible=True, text=f"{o_tag} into the pull-out {o_side} ({t[a]:.0f} s): not chosen, because {why}."))
    return out


def check_why_not(items, row):
    """(ok, problems): infeasible ones really are infeasible; feasible ones pass validate() (numbers, no wrong yielder)."""
    act = decide(row)
    feas = dict(zip(ACTIONS, _feasible(_frame([row]))[0]))
    probs = []
    for it in items:
        if it["feasible"] != bool(feas[it["action"]]):
            probs.append(f"{it['action']} feasibility wrong")
        if it["feasible"]:
            body = re.sub(r"^[AB] into the pull-out (ahead|behind)", "", it["text"])      # the option name itself
            ok, p = validate(body, row, act)
            probs += [f"{it['action']}: {x}" for x in p]
    if {it["action"] for it in items} != set(ACTIONS) - {act}:
        probs.append("not every other option is explained")
    return not probs, probs
