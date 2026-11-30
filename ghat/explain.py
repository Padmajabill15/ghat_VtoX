"""Rule-based who-yields decision, template explanation and safety checks. No model, no LLM.
SIMULATOR-DERIVED, UNVERIFIED vs IRC:SP:48. A = the uphill vehicle, B = the downhill one.
CAVEATS: the rule choices (pull-out behind first, downhill yields) were picked looking at all three roads, so
the leave-one-road-out regret is slightly optimistic. The ambulance rule is a safety policy; the cost metric
cannot validate it. The trust_check message format (pos_m, speed_kmh, t, offset_m) is assumed.

decide(row)   -> action in ACTIONS (feasible only) or None (rule v2); decide_v1 = earlier rule
explain(...)  -> list of steps ({"step", "text", "data"}) as plain data
validate(...) -> (ok, problems): text must keep the decision, name only feasible pull-outs, add no new numbers
trust_check() -> (ok, reason): ignore a warning message that cannot be right
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ghat.dataset import ACTIONS  # noqa: E402
from scripts.train_models import yield_time  # noqa: E402

RULES = ("ambulance_first", "heavy_uphill_keeps_going", "shorter_time_to_clear", "only_option", "downhill_yields")
AHEAD_PENALTY = 1e5
MAX_SPEED_KMH, MAX_AGE_S, MAX_OFFSET_M = 100.0, 10.0, 15.0


def _frame(rows):
    return rows if isinstance(rows, pd.DataFrame) else pd.DataFrame([dict(r) for r in rows])


def _feasible(df):
    cols = [f"feasible_{a}" for a in ACTIONS]
    if all(c in df for c in cols):
        return df[cols].to_numpy(bool)
    # live row without labels: a side is feasible if a usable pull-out distance is known
    return np.stack([df[f"{a[0].lower()}_po_{a.split('_')[1]}_m"].notna().to_numpy() for a in ACTIONS], axis=1)


def _times(df, feas):
    """(n,4) time to clear for each action, inf where infeasible (order of ACTIONS)."""
    t = np.stack([yield_time(df, a[0].lower(), a.split("_")[1]).to_numpy() for a in ACTIONS], axis=1)
    return np.where(feas, t, np.inf)


def decide_frame(rows, version=2):
    """Vectorised decide(): (actions array, rule array). Action is None when nothing is feasible.
    v2 (default): ambulance first; else downhill (B) yields, so a heavy uphill vehicle keeps going.
    v1: ambulance first; heavy uphill keeps going; else the shorter time-to-clear yields."""
    df = _frame(rows).reset_index(drop=True)
    t = _times(df, _feasible(df))
    ta, tb = t[:, :2].min(axis=1), t[:, 2:].min(axis=1)
    a_amb, b_amb = (df.a_type == "ambulance").to_numpy(), (df.b_type == "ambulance").to_numpy()
    a_heavy = df.a_heavy.to_numpy() == 1
    # True = B yields
    default = np.where(a_heavy, True, tb <= ta) if version == 1 else np.ones(len(df), bool)
    b_yields = np.where(a_amb & ~b_amb, True, np.where(b_amb & ~a_amb, False, default))
    other = (RULES[1], RULES[2]) if version == 1 else (RULES[4], RULES[4])
    rule = np.where(a_amb ^ b_amb, RULES[0], np.where(a_heavy, other[0], other[1]))
    # the chosen yielder has no feasible way out: the other one yields
    a_has, b_has = np.isfinite(ta), np.isfinite(tb)
    fallback = np.where(b_yields, ~b_has, ~a_has) & (a_has | b_has)
    b_yields = np.where(fallback, ~b_yields, b_yields)
    rule = np.where(fallback, RULES[3], rule)
    inf = np.full(len(df), np.inf)
    # side: reversing to the pull-out behind wins whenever it is feasible (the labels favour it ~3:1 even though
    # it takes longer); pulling ahead only if reversing is impossible. Chosen by the data, see scripts/eval_rule.py.
    ts = t + np.array([AHEAD_PENALTY, 0, AHEAD_PENALTY, 0])
    sc = np.where(b_yields[:, None], np.stack([inf, inf, ts[:, 2], ts[:, 3]], axis=1),
                  np.stack([ts[:, 0], ts[:, 1], inf, inf], axis=1))
    act = np.array(ACTIONS, dtype=object)[sc.argmin(axis=1)]
    none = ~np.isfinite(sc.min(axis=1))
    act[none] = None
    return act, np.where(none, "none", rule)


def decide(row):
    return decide_frame([row])[0][0]


def decide_v1(row):
    return decide_frame([row], version=1)[0][0]


def _rule(row):
    return decide_frame([row])[1][0]


# ---------- explanation ----------
def _art(word):
    return "an" if str(word)[:1].lower() in "aeiou" else "a"


def _kmh(v):
    return round(float(v) * 3.6)


def explain(row, action):
    """Template steps for a decision. Raises ValueError if action is not a feasible action of this row."""
    df = _frame([row])
    r = df.iloc[0]
    feas = dict(zip(ACTIONS, _feasible(df)[0]))
    t = dict(zip(ACTIONS, _times(df, _feasible(df))[0]))
    if action is None:
        return [{"step": "decision", "data": {"action": None},
                 "text": "No pull-out is possible for either vehicle. Both stop and wait."}]
    if not feas.get(action):
        raise ValueError(f"{action} is not feasible")
    tag, side = action.split("_")
    other = "B" if tag == "A" else "A"
    rule = _rule(row)
    gap, avis, bvis = round(float(r.gap_m)), round(float(r.a_vis)), round(float(r.b_vis))
    steps = [{"step": "situation", "data": {"a_type": r.a_type, "b_type": r.b_type, "a_kmh": _kmh(r.a_speed),
                                           "b_kmh": _kmh(r.b_speed), "gap_m": gap},
              "text": (f"A is {_art(r.a_type)} {r.a_type} going uphill at {_kmh(r.a_speed)} km/h. "
                       f"B is {_art(r.b_type)} {r.b_type} going downhill at {_kmh(r.b_speed)} km/h. The gap is {gap} m.")}]
    blind = bool(r.blind_between or r.blind_mid)
    steps.append({"step": "visibility", "data": {"blind": blind, "a_vis_m": avis, "b_vis_m": bvis},
                  "text": ("A bend hides the vehicles from each other. " if blind else "Nothing hides the vehicles from each other. ")
                          + f"A can see {avis} m ahead, B can see {bvis} m ahead."})
    feas_list = [a for a in ACTIONS if feas[a]]
    steps.append({"step": "options", "data": {a: round(float(t[a])) for a in feas_list},
                  "text": "Ways to get out of the way: " + "; ".join(f"{a[0]} into the pull-out {a.split('_')[1]} ({t[a]:.0f} s)" for a in feas_list) + "."})
    why = {"ambulance_first": f"The ambulance goes first, so {tag} gives way.",
           "heavy_uphill_keeps_going": "A heavy vehicle going uphill keeps going, so B gives way.",
           "downhill_yields": f"The uphill vehicle has priority, so {tag} gives way.",
           "shorter_time_to_clear": f"{tag} clears the road sooner, so {tag} gives way.",
           "only_option": f"Only {tag} can pull out, so {tag} gives way."}[rule]
    steps.append({"step": "rule", "data": {"rule": rule}, "text": why})
    steps.append({"step": "decision", "data": {"action": action, "yielder": tag, "side": side},
                  "text": f"{tag} waits in the pull-out {side}, {t[action]:.0f} s away."
                          + (" That is a long way to go, so expect a long wait." if t[action] > 600 else "")})
    steps.append({"step": "warning_" + tag, "data": {"to": tag},
                  "text": f"{tag}: slow down and pull into the pull-out {side}. Wait until the road is clear."})
    steps.append({"step": "warning_" + other, "data": {"to": other},
                  "text": f"{other}: keep going slowly. The other vehicle is waiting for you."})
    return steps


# ---------- validation ----------
_NUM = re.compile(r"\d+(?:\.\d+)?")
_SENT = re.compile(r"(?<=[.!?])\s+")


def _allowed_numbers(row):
    df = _frame([row])
    r = df.iloc[0]
    vals = [r.a_speed, r.b_speed, r.gap_m, r.a_vis, r.b_vis, r.a_speed * 3.6, r.b_speed * 3.6]
    vals += [r[f"{x}_po_{s}_m"] for x in "ab" for s in ("ahead", "behind") if pd.notna(r[f"{x}_po_{s}_m"])]
    vals += [x for x in _times(df, _feasible(df))[0] if np.isfinite(x)]
    out = set()
    for v in vals:
        out |= {f"{v:.0f}", f"{v:.1f}", f"{v:.1f}".rstrip("0").rstrip(".")}
    return out


def validate(text_or_steps, row, action):
    """(ok, problems): decision unchanged, only feasible pull-outs named, no numbers that are not in the row."""
    df = _frame([row])
    feas = dict(zip(ACTIONS, _feasible(df)[0]))
    steps = text_or_steps if isinstance(text_or_steps, list) else [{"step": "text", "text": text_or_steps}]
    problems, allowed = [], _allowed_numbers(row)
    if action is not None and not feas.get(action):
        problems.append(f"decision {action} is not feasible")
    for s in steps:
        d = s.get("data") or {}
        if s["step"] == "decision" and "action" in d and d["action"] != action:
            problems.append(f"decision step says {d['action']}, decision is {action}")
        m = re.search(r"\b([AB]) gives way", s["text"])
        if m and action is not None and m.group(1) != action.split("_")[0]:
            problems.append(f"text says {m.group(1)} gives way, decision has {action.split('_')[0]} yielding")
        for sent in _SENT.split(s["text"]):
            tags = set(re.findall(r"\b([AB])\b", sent))
            if len(tags) != 1:
                continue
            for side in re.findall(r"\b(ahead|behind)\b", sent):
                named = f"{next(iter(tags))}_{side}"
                if not feas.get(named):
                    problems.append(f"names infeasible pull-out {named}")
                elif re.search(r"\bwaits?\b", sent) and named != action:
                    problems.append(f"sentence has {named} waiting, decision is {action}")
        problems += [f"number {n} not in row" for n in _NUM.findall(s["text"]) if n not in allowed]
    return not problems, problems


# ---------- trust ----------
def trust_check(message, road, now=None):
    """(ok, reason). message: pos_m (along road), speed_kmh, t (unix s), optional offset_m (sideways).
    road: object with .s (chainage array, m), a length in m, or a dict with 'length_m'."""
    now = time.time() if now is None else now
    length = road["length_m"] if isinstance(road, dict) else (road if np.isscalar(road) else float(road.s[-1]))
    try:
        pos, spd, ts = float(message["pos_m"]), float(message["speed_kmh"]), float(message["t"])
    except (KeyError, TypeError, ValueError):
        return False, "missing or bad field"
    if not all(np.isfinite([pos, spd, ts])):
        return False, "non-finite field"
    if not 0.0 <= pos <= length or abs(float(message.get("offset_m", 0.0))) > MAX_OFFSET_M:
        return False, "position off the road"
    if spd < 0 or spd > MAX_SPEED_KMH:
        return False, "speed out of range"
    if now - ts > MAX_AGE_S:
        return False, "timestamp too old"
    return True, "ok"


# ---------- optional AI rewording (checked by validate) ----------
PARAPHRASE_PROMPT = (
    "Rewrite these steps for a driver in short, simple English (one short paragraph). Rules: keep the letters A "
    "and B exactly as they are; keep who gives way and which pull-out (ahead/behind); do not add, round or change "
    "any number; do not add new facts. Steps:\n{steps}\nRewritten text:")


def ollama_llm(model=None, url=None, timeout=60, temperature=0.2):
    """Return a function prompt -> text that asks a local Ollama server (https://ollama.com, free, offline).
    Model from GHAT_LLM_MODEL (default llama3.2:1b), server from OLLAMA_URL (default http://localhost:11434)."""
    import json
    import os
    import urllib.request
    model = model or os.environ.get("GHAT_LLM_MODEL", "llama3.2:1b")
    url = (url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/") + "/api/generate"

    def ask(prompt):
        body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                           "options": {"temperature": float(temperature)}}).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["response"].strip()
    return ask


def paraphrase(steps, row, action, llm=None, tries=2):
    """Ask a language model to reword the template steps, then CHECK the result with validate().
    Returns (text, source, problems). source = "ai" if a reworded text passed the check, else "template"
    (the fixed template text is returned when the model is unreachable or every try fails the check)."""
    template = " ".join(s["text"] for s in steps)
    llm = llm or ollama_llm()
    prompt = PARAPHRASE_PROMPT.format(steps="\n".join(f"- {s['text']}" for s in steps))
    problems = []
    for _ in range(tries):
        try:
            text = llm(prompt)
        except Exception as e:  # no server, no model, timeout
            return template, "template", [f"language model not reachable: {str(e)[:120]}"]
        ok, problems = validate(text, row, action)
        if ok and text:
            return text, "ai", []
    return template, "template", problems
