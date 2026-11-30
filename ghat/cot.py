"""Chain-of-thought (CoT) reasoning that is always CHECKED. Optional; nothing else depends on it.

1. cot_decide()     a language model reasons step by step to a who-gives-way decision. Every chain is checked by
                    explain.validate() (no invented numbers, no infeasible pull-out, conclusion = decision).
2. self-consistency cot_decide(k=5): k chains, majority vote over the VALID ones; if too few agree, the system says
                    "unsure" and falls back to rule v2. A road system should never act on reasoning it cannot check.
3. trust_chain()    step-by-step plausibility check of a V2V message against the same sender's previous ACCEPTED
                    message (time order, position jump, claimed speed vs actual movement). No model needed.
4. diversion_chain() the reasoning behind a jam-limit diversion, with check_diversion_chain() on its numbers.

The language model is any function prompt -> text (explain.ollama_llm() for a local Ollama model). Tests use stand-ins.
"""
import math
import re
from collections import Counter

import numpy as np

from ghat.dataset import ACTIONS
from ghat.explain import _feasible, _frame, _times, decide, explain, validate

# ---------------------------------------------------------------- 1 + 2: who gives way
PROMPT_RULES = """You decide who gives way on a ONE-LANE ghat road. Vehicle A is going uphill, vehicle B downhill.
Facts:
{facts}
Road rules, in this order:
1. An ambulance never gives way if the other vehicle can.
2. Otherwise the downhill vehicle (B) gives way. A heavy vehicle going uphill keeps going.
3. The vehicle that gives way uses the pull-out behind it if it can; otherwise the pull-out ahead.
4. Only choose a way out that is listed in the facts.
Think step by step in 3 to 5 short sentences. Call the vehicles A and B. Use ONLY numbers that appear in the facts;
do not calculate new numbers and do not number your sentences. Say "A gives way" or "B gives way".
Last line, exactly: DECISION: <one of {options}>"""

PROMPT_OPEN = """You decide who gives way on a ONE-LANE ghat road. Vehicle A is going uphill, vehicle B downhill.
Facts:
{facts}
Goals: keep everyone safe; an ambulance should not be delayed; otherwise keep the total waiting time low.
Starting again uphill is hard for heavy vehicles. Reversing on a blind road is slow and risky.
Think step by step in 3 to 5 short sentences. Call the vehicles A and B. Use ONLY numbers that appear in the facts;
do not calculate new numbers and do not number your sentences. Say "A gives way" or "B gives way".
Last line, exactly: DECISION: <one of {options}>"""

_DEC = re.compile(r"DECISION\s*:\s*\**\s*([AB])[\s_\-]*(ahead|behind)", re.I)
_STEPNUM = re.compile(r"(?mi)^\s*(?:step\s*)?\d+\s*[\.\):\-]\s*")


def facts(row):
    """The facts a model may use: the situation, visibility and option steps of explain() (they do not depend on
    the decision). Returns (text, list of feasible options)."""
    df = _frame([row])
    feas = dict(zip(ACTIONS, _feasible(df)[0]))
    act = decide(row)
    if act is None:
        return None, []
    steps = explain(row, act)[:3]
    r = df.iloc[0]
    extra = []
    for tag, t, h in (("A", r.a_type, r.a_heavy), ("B", r.b_type, r.b_heavy)):
        if t == "ambulance":
            extra.append(f"{tag} is an ambulance.")
        elif h:
            extra.append(f"{tag} is a heavy vehicle.")
    lines = [s["text"] for s in steps] + extra
    return "\n".join(f"- {x}" for x in lines), [a for a in ACTIONS if feas[a]]


def prompt_for(row, style="open"):
    f, opts = facts(row)
    if f is None:
        return None, []
    tpl = PROMPT_RULES if style == "rules" else PROMPT_OPEN
    return tpl.format(facts=f, options=", ".join(opts)), opts


def parse_decision(text):
    m = _DEC.search(text or "")
    return f"{m.group(1).upper()}_{m.group(2).lower()}" if m else None


def check_chain(text, row, action):
    """(ok, problems) for one reasoning chain: a decision line, a feasible decision, and validate() on the reasoning."""
    if action is None:
        return False, ["no DECISION line"]
    feas = dict(zip(ACTIONS, _feasible(_frame([row]))[0]))
    if not feas.get(action):
        return False, [f"decision {action} is not a usable way out"]
    body = _DEC.sub("", _STEPNUM.sub("", text or ""))
    ok, problems = validate(body, row, action)
    return ok, problems


def cot_decide(row, llm, k=1, min_agree=0.6, style="open"):
    """Ask the model k times. Majority over VALID chains; agreement is counted over all k (invalid = disagree).
    Returns dict(action, source, agreement, rule_action, chains[...]). source:
      "ai"                     the checked majority answer
      "rule: no valid chain"   every chain failed the check (or the model was unreachable)
      "rule: models disagree"  valid chains, but agreement < min_agree -> unsure -> rule v2"""
    rule_act = decide(row)
    p, _ = prompt_for(row, style)
    out = dict(rule_action=rule_act, chains=[], agreement=0.0)
    if p is None:
        return dict(out, action=None, source="no way out for either vehicle")
    for _ in range(k):
        try:
            text = llm(p)
        except Exception as e:  # no server, no model, timeout
            out["chains"].append(dict(text="", action=None, valid=False, problems=[f"model not reachable: {str(e)[:100]}"]))
            break
        act = parse_decision(text)
        ok, probs = check_chain(text, row, act)
        out["chains"].append(dict(text=text, action=act, valid=ok, problems=probs))
    valid = [c["action"] for c in out["chains"] if c["valid"]]
    if not valid:
        return dict(out, action=rule_act, source="rule: no valid chain")
    top, n = Counter(valid).most_common(1)[0]
    out["agreement"] = n / k
    if out["agreement"] < min_agree:
        return dict(out, action=rule_act, source="rule: models disagree")
    return dict(out, action=top, source="ai")


def chain_from_rule(row):
    """A correct chain written from rule v2 (used as a stand-in 'model' in tests and dry runs)."""
    act = decide(row)
    steps = [s["text"] for s in explain(row, act) if s["step"] in ("situation", "options", "rule", "decision")]
    return " ".join(steps) + f"\nDECISION: {act}"


# ---------------------------------------------------------------- 3: message trust, step by step
MAX_SPEED_KMH, MAX_AGE_S, MAX_OFFSET_M, SPEED_TOL_KMH = 100.0, 10.0, 15.0, 25.0
GPS_ERR_M, MIN_BASELINE_S = 3.0, 2.0   # ASSUMED position error per message; preferred gap to the compared message


def trust_chain(msg, prev=None, road_length=None, now=None):
    """(ok, reason, steps). msg/prev: dict(pos_m, speed_kmh, t, offset_m). prev = the same sender's last ACCEPTED message.
    Every step is a short sentence with the numbers it used; the first failed step decides."""
    steps = []

    def step(text, ok):
        steps.append(dict(text=text, ok=ok))
        return ok
    try:
        pos, spd, t = float(msg["pos_m"]), float(msg["speed_kmh"]), float(msg["t"])
        off = float(msg.get("offset_m", 0.0) or 0.0)
    except (KeyError, TypeError, ValueError):
        step("A field is missing or is not a number.", False)
        return False, "missing or bad field", steps
    if not step("All fields are numbers." if all(map(math.isfinite, (pos, spd, t, off))) else "A field is not a finite number.",
                all(map(math.isfinite, (pos, spd, t, off)))):
        return False, "non-finite field", steps
    L = float(road_length) if road_length is not None else math.inf
    if not step(f"Position {pos:.0f} m is {'on' if 0 <= pos <= L else 'off'} the road (0 to {L:.0f} m), "
                f"{abs(off):.0f} m sideways (limit {MAX_OFFSET_M:.0f} m).", 0 <= pos <= L and abs(off) <= MAX_OFFSET_M):
        return False, "position off the road", steps
    if not step(f"Claimed speed {spd:.0f} km/h is {'within' if 0 <= spd <= MAX_SPEED_KMH else 'outside'} 0 to {MAX_SPEED_KMH:.0f} km/h.",
                0 <= spd <= MAX_SPEED_KMH):
        return False, "speed out of range", steps
    if now is not None:
        age = now - t
        if not step(f"The message is {age:.1f} s old (limit {MAX_AGE_S:.0f} s).", age <= MAX_AGE_S):
            return False, "timestamp too old", steps
    if prev is None:
        step("No earlier message from this vehicle to compare with.", True)
        return True, "ok", steps
    dt = t - float(prev["t"])
    if not step(f"It was sent {dt:.1f} s after this vehicle's previous message"
                + ("." if dt > 0 else ", so it is a replayed or out-of-order message."), dt > 0):
        return False, "replayed or out of order", steps
    moved = abs(pos - float(prev["pos_m"]))
    implied = moved / dt * 3.6
    allow = SPEED_TOL_KMH + 2 * GPS_ERR_M / dt * 3.6          # position error of both messages, spread over dt
    step(f"It moved {moved:.0f} m in {dt:.1f} s, which is {implied:.0f} km/h.", True)
    if not step(f"It claims {spd:.0f} km/h; the difference is {abs(implied - spd):.0f} km/h "
                f"(allowed {allow:.0f} km/h, including {GPS_ERR_M:.0f} m position error).", abs(implied - spd) <= allow):
        why = "position jump" if implied > spd else "speed does not match movement"
        return False, why, steps
    return True, "ok", steps


def trust_track(messages, road_length=None, now_key="now"):
    """Run trust_chain over one sender's messages in time order. Each is compared with an ACCEPTED message at least
    MIN_BASELINE_S earlier when there is one (GPS jitter matters less over a longer gap), else the latest accepted one."""
    out, acc = [], []
    for m in messages:
        try:
            t = float(m["t"])
            base = [a for a in acc if t - float(a["t"]) >= MIN_BASELINE_S]
        except (KeyError, TypeError, ValueError):
            base = []
        prev = base[-1] if base else (acc[-1] if acc else None)
        if acc and prev is not acc[-1] and float(m.get("t", 0)) <= float(acc[-1]["t"]):
            prev = acc[-1]                            # replay / out-of-order is judged against the latest message
        ok, why, steps = trust_chain(m, prev, road_length, m.get(now_key))
        out.append((ok, why, steps))
        if ok:
            acc.append(m)
    return out


# ---------------------------------------------------------------- 4: diversion reasoning
def diversion_chain(d, jam_limit_m, detour_s, name="The vehicle"):
    """Steps explaining one diversion record (Sim.diversions row)."""
    jam, at, lim = d["jam_m"] / 1000, d["standoff_m"] / 1000, jam_limit_m / 1000
    return [
        f"Two vehicles are stuck face to face at km {at:.2f}.",
        f"Joining now, {name} would wait {jam:.2f} km behind that stand-off.",
        f"{jam:.2f} km is more than the {lim:.2f} km jam limit.",
        f"So {name} should not enter the ghat road and should take the other route.",
        f"The other route is assumed to take about {detour_s / 60:.0f} min longer.",
    ]


def check_diversion_chain(steps, d, jam_limit_m, detour_s):
    """(ok, problems): every number in the chain comes from the record, and the comparison is true."""
    allowed = {f"{d['jam_m'] / 1000:.2f}", f"{d['standoff_m'] / 1000:.2f}", f"{jam_limit_m / 1000:.2f}", f"{detour_s / 60:.0f}"}
    allowed |= {str(d.get("vid", "")), str(d.get("id", ""))}
    probs = [f"number {n} not in the record" for s in steps for n in re.findall(r"\d+(?:\.\d+)?", s) if n not in allowed]
    if not d["jam_m"] > jam_limit_m:
        probs.append("jam is not longer than the limit")
    return not probs, probs


def summarize_runs(rows, label_col="label"):
    """Accuracy and regret for experiment rows (used by scripts/cot_experiment.py)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    res = {}
    for col in ("rule_action", "ai_first", "ai_majority", "final_action"):
        if col not in df:
            continue
        acts = df[col]
        cost = [r[f"cost_{a}"] if isinstance(a, str) and f"cost_{a}" in r else np.nan for a, (_, r) in zip(acts, df.iterrows())]
        reg = np.array(cost, float) - df.label_cost.to_numpy(float)
        res[col] = dict(n=int(acts.notna().sum()), accuracy=float((acts == df[label_col]).mean()), mean_regret=float(np.nanmean(reg)))
    return res
