"""Checked step-by-step reasoning (chain of thought) for the decisions that PREVENT trouble before it happens:
pull-out look-ahead, fair one-way turns at the entrances, and route choice. Optional add-on: delete this file and its
blocks in app.py to remove it; the simulator options (lookahead, entry_turns, route_aware) default to off.
Every chain is built only from the simulator's own log, and check_*() re-tests every number and comparison.
"""
import re


def _name(sim, vid):
    v = next((x for x in sim.vehicles if x.vid == vid), None)
    if v is None:
        return f"vehicle #{vid}"
    return f"{v.vtype} #{vid} ({'uphill' if v.dir == sim.up_dir else 'downhill'})"


def _km(x):
    return f"{x / 1000:.2f}"


# ---------------------------------------------------------------- 1. look-ahead and entry turns
def hold_chain(sim, e):
    """Steps for one look-ahead entry (kind 'pullout' or 'entry')."""
    v, w = _name(sim, e["vid"]), _name(sim, e["wid"])
    if e["kind"] == "entry":
        veh = next(x for x in sim.vehicles if x.vid == e["vid"])
        end = "bottom" if veh.dir == sim.up_dir else "top"
        st = [f"{v} is at the {end} entrance."]
        if e["n_on"]:
            st.append(f"{e['n_on']} oncoming vehicle(s) are on the road; the nearest is {w} at km {e['w_km']:.2f}.")
            st.append("Entering now could put them face to face on the one-lane road, where a queue cannot get past.")
        else:
            st.append(f"{w} has waited {e['turn_wait']:.0f} s at the other end, more than the "
                      f"{sim.p.turn_s:.0f} s limit, so it is the other end's turn.")
        st.append("Decision: wait at the entrance (fair one-way turns).")
        return st
    st = [f"{v} is at km {_km(e['v_pos'])}; it knows about {w} at km {_km(e['w_pos'])} ({e['how']}).",
          f"The next free pull-out is #{e['po_id']} at km {_km(e['x_in'])}. After it the road is one lane until km "
          f"{_km(e['x_end'])}" + (f" (pull-out #{e['end_id']})." if e["end_id"] is not None else " (the road end).")]
    if e["inside"]:
        st.append(f"{w} is already inside that stretch, so it cannot get out of the way.")
    else:
        st.append(f"{w} reaches km {_km(e['x_end'])} in {e['eta_w_end']:.0f} s; {v} needs {e['eta_v_end']:.0f} s to get "
                  f"through. {e['eta_w_end']:.0f} s is less than {e['eta_v_end']:.0f} s, so they would meet inside it.")
        if e["w_type"] == "ambulance" and e["v_type"] != "ambulance":
            st.append(f"{w} is an ambulance, so it goes first.")
        else:
            st.append(f"{w} gets there before {v} even reaches the pull-out ({e['eta_w_end']:.0f} s vs "
                      f"{e['eta_v_in']:.0f} s), so {v} is the one to wait.")
    st.append(f"Decision: {v} waits in pull-out #{e['po_id']} now, instead of meeting {w} where nobody can pull in.")
    return st


def check_hold_chain(steps, sim, e):
    probs = []
    nums = {str(e["vid"]), str(e["wid"])}
    if e["kind"] == "entry":
        nums |= {str(e["n_on"]), f"{sim.p.turn_s:.0f}"}
        if e.get("w_km") is not None:
            nums.add(f"{e['w_km']:.2f}")
        if e.get("turn_wait") is not None:
            nums.add(f"{e['turn_wait']:.0f}")
            if not e["turn_wait"] > sim.p.turn_s:
                probs.append("turn wait is not over the limit")
        if not e["n_on"] and e.get("turn_wait") is None:
            probs.append("held with no reason")
    else:
        nums |= {_km(e[k]) for k in ("v_pos", "w_pos", "x_in", "x_end")} | {str(e["po_id"]), str(e["end_id"])}
        nums |= {f"{e[k]:.0f}" for k in ("eta_w_end", "eta_v_end", "eta_v_in")}
        a, b = sorted((e["x_in"], e["x_end"]))
        if e["inside"] != (a < e["w_pos"] < b):
            probs.append("'inside the stretch' does not match the positions")
        if not e["inside"]:
            if not e["eta_w_end"] < e["eta_v_end"]:
                probs.append("they would not meet inside the stretch")
            amb = e["w_type"] == "ambulance" and e["v_type"] != "ambulance"
            if not amb and not e["eta_w_end"] <= e["eta_v_in"]:
                probs.append("the other vehicle does not get there first")
    for s in steps:
        for n in re.findall(r"\d+(?:\.\d+)?", s):
            if n not in nums:
                probs.append(f"number {n} not in the log")
        for x, y in re.findall(r"(\d+) s is less than (\d+) s", s):
            if not float(x) < float(y):
                probs.append(f"'{x} s is less than {y} s' is false")
    return not probs, probs


# ---------------------------------------------------------------- 2. route choice
WHY = {"turns": "fair turns: until the oncoming vehicles have left the road",
       "standoff": "a stand-off ahead: until the deadlock is cleared",
       "clear": "the road is clear"}


def route_chain(sim, r):
    v = _name(sim, r["vid"])
    st = [f"{v} is waiting at the entrance. Expected wait: {r['base_s']:.0f} s ({WHY[r['why']]})"
          + (f" + {r['ahead']} vehicle(s) ahead x 10 s = {r['wait_s']:.0f} s." if r["ahead"] else "."),
          f"This ghat: {r['free_s']:.0f} s driving + {r['wait_s']:.0f} s waiting = {r['ghat_s']:.0f} s.",
          f"Other route: {r['other_s']:.0f} s.",
          f"{r['other_s']:.0f} s is less than {r['ghat_s']:.0f} s, so take the other route "
          f"(about {r['ghat_s'] - r['other_s']:.0f} s faster)."]
    return st


def check_route_chain(steps, r):
    probs = []
    if abs(r["free_s"] + r["wait_s"] - r["ghat_s"]) > 1:
        probs.append("driving + waiting does not add up")
    if abs(r["base_s"] + 10 * r["ahead"] - r["wait_s"]) > 1:
        probs.append("queue wait does not add up")
    if not r["other_s"] < r["ghat_s"]:
        probs.append("the other route is not faster")
    nums = {f"{r[k]:.0f}" for k in ("base_s", "wait_s", "free_s", "ghat_s", "other_s")}
    nums |= {str(r["ahead"]), "10", f"{r['ghat_s'] - r['other_s']:.0f}", str(r["vid"])}
    for s in steps:
        for n in re.findall(r"\d+(?:\.\d+)?", s):
            if n not in nums:
                probs.append(f"number {n} not in the log")
        for x, y in re.findall(r"(\d+) s is less than (\d+) s", s):
            if not float(x) < float(y):
                probs.append(f"'{x} s is less than {y} s' is false")
    return not probs, probs


def compare_routes(ghat_free_s, wait_s, routes, rain=False):
    """Route table for a car arriving now. routes: [{name, length_km, speed_kmh}] (ASSUMED or user numbers).
    rain: other routes 10% slower (ASSUMED). Returns (rows sorted fastest first, steps)."""
    rows = [dict(route="This ghat", drive_s=ghat_free_s, wait_s=wait_s, total_s=ghat_free_s + wait_s)]
    for r in routes:
        sp = float(r["speed_kmh"]) * (0.9 if rain else 1.0)
        t = float(r["length_km"]) / sp * 3600
        rows.append(dict(route=str(r["name"]), drive_s=t, wait_s=0.0, total_s=t))
    rows.sort(key=lambda x: x["total_s"])
    st = [f"{x['route']}: {x['drive_s'] / 60:.1f} min driving" + (f" + {x['wait_s'] / 60:.1f} min waiting" if x["wait_s"] else "")
          + f" = {x['total_s'] / 60:.1f} min." for x in rows]
    if rain:
        st.insert(0, "It is raining: the other routes are assumed 10% slower.")
    st.append(f"Fastest: {rows[0]['route']} ({rows[0]['total_s'] / 60:.1f} min).")
    return rows, st


# ---------------------------------------------------------------- 3. ambulance priority (notifications)
def amb_chain(sim, e):
    """Steps for one ambulance-priority instruction (kinds: queue_jump, entry_hold, make_way, oncoming_wait)."""
    v, amb = _name(sim, e["vid"]), _name(sim, e["amb"])
    veh = next(x for x in sim.vehicles if x.vid == e["vid"])
    end = "bottom" if veh.dir == sim.up_dir else "top"
    if e["kind"] == "queue_jump":
        return [f"{amb} is waiting at the {end} entrance behind {e['n_ahead']} vehicle(s).",
                "An ambulance goes first, so it moves to the front of the queue.",
                "Decision: the ambulance enters next."]
    if e["kind"] == "entry_hold":
        st = [f"{v} is waiting at the {end} entrance."]
        st.append(f"{amb} is on the one-lane road at km {e['amb_km']:.2f}, coming towards this entrance."
                  if e["amb_on_road"] else f"{amb} is waiting at the other entrance and takes the next turn.")
        st.append("Decision: hold here and do not enter until the ambulance has passed.")
        return st
    if e["kind"] == "make_way":
        return [f"{amb} is {e['dist_m']:.0f} m behind {v}, going the same way.",
                f"The next free pull-out for {v} is #{e['po_id']} at km {e['po_km']:.2f}, {e['po_ahead_m']:.0f} m ahead.",
                f"Decision: {v} pulls into pull-out #{e['po_id']} and waits until the ambulance has passed."]
    return [f"{amb} is coming towards {v}, {e['dist_m']:.0f} m away.",
            f"Pull-out #{e['po_id']} at km {e['po_km']:.2f} is {e['po_ahead_m']:.0f} m ahead. {e['po_ahead_m']:.0f} m is less "
            f"than {e['dist_m']:.0f} m, so {v} reaches it before the ambulance.",
            f"Decision: {v} pulls into pull-out #{e['po_id']} and waits until the ambulance has passed."]


def check_amb_chain(steps, sim, e):
    """(ok, problems): numbers from the log, comparisons true, the instruction is consistent with the situation."""
    probs = []
    amb = next((x for x in sim.vehicles if x.vid == e["amb"]), None)
    if amb is None or amb.vtype != "ambulance":
        probs.append("the vehicle given priority is not an ambulance")
    nums = {str(e["vid"]), str(e["amb"])}
    if e["kind"] == "queue_jump":
        nums.add(str(e["n_ahead"]))
        if e["n_ahead"] < 1:
            probs.append("nobody was ahead in the queue")
    elif e["kind"] == "entry_hold":
        nums.add(f"{e['amb_km']:.2f}")
        v = next(x for x in sim.vehicles if x.vid == e["vid"])
        if amb is not None and amb.dir == v.dir:
            probs.append("held for an ambulance going the same way")
    else:
        nums |= {f"{e['dist_m']:.0f}", str(e["po_id"]), f"{e['po_km']:.2f}", f"{e['po_ahead_m']:.0f}"}
        v = next(x for x in sim.vehicles if x.vid == e["vid"])
        if amb is not None and (amb.dir == v.dir) != (e["kind"] == "make_way"):
            probs.append("direction does not match the instruction")
        if e["dist_m"] > sim.p.amb_notify_m:
            probs.append("told from further away than the notification range")
        if e["kind"] == "oncoming_wait" and not e["po_ahead_m"] < e["dist_m"]:
            probs.append("the pull-out is not before the ambulance")
    for s in steps:
        for n in re.findall(r"\d+(?:\.\d+)?", s):
            if n not in nums:
                probs.append(f"number {n} not in the log")
        for x, y in re.findall(r"(\d+) m is less than (\d+) m", s):
            if not float(x) < float(y):
                probs.append(f"'{x} m is less than {y} m' is false")
    return not probs, probs
