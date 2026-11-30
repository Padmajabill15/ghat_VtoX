"""Statistics and plain-language alerts over a simulator meetings log.

Pure functions over the (veh, meet) tables from ghat.sim.Sim.results(), so they can be unit-tested and used
by the web page. Everything here describes SIMULATED meetings under assumed parameters.

A meeting row is "warned" when at least one driver knew about the other BEFORE the fronts touched
(`warned_before`). For a collision, the warning lead time is t_contact - t, where t is the moment the
first driver learned about the other vehicle.
"""
from __future__ import annotations

import math

import pandas as pd


def _col(meet, name, default):
    return meet[name] if name in meet else pd.Series([default] * len(meet), index=meet.index)


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def stats(meet, veh):
    """Headline numbers for the statistics panel."""
    n = len(meet)
    if n == 0:
        return dict(vehicles=len(veh), meetings=0, collisions=0, vehicles_collided=0, near_misses=0,
                    warned_meetings=0, collisions_warned=0, collisions_unwarned=0, mean_warning_lead_s=math.nan,
                    deadlock_warnings=0, deadlocks=0)
    coll = meet[meet.collision.astype(bool)]
    warned = _col(meet, "warned_before", False).astype(bool)
    cw = coll[_col(coll, "warned_before", False).astype(bool)]
    lead = (_col(cw, "t_contact", math.nan) - cw.t).dropna() if len(cw) else pd.Series(dtype=float)
    ids = set(coll.a.astype(int)) | set(coll.b.astype(int))
    return dict(
        vehicles=int(len(veh)),
        meetings=int(n),
        collisions=int(len(coll)),
        vehicles_collided=len(ids),
        near_misses=int(meet.near_miss.astype(bool).sum()),
        warned_meetings=int(warned.sum()),
        collisions_warned=int(len(cw)),
        collisions_unwarned=int(len(coll) - len(cw)),
        mean_warning_lead_s=round(float(lead.mean()), 1) if len(lead) else math.nan,
        deadlock_warnings=int(_col(meet, "t_deadlock_warn", math.nan).notna().sum()),
        deadlocks=int(meet.deadlock.astype(bool).sum()),
    )


def _name(veh, v):
    r = veh.set_index("vid").loc[int(v)]
    return f"{r.vtype.replace('_', ' ')} #{int(v)} ({'uphill' if r.uphill else 'downhill'})"


def alerts(meet, veh, diversions=None, jam_limit_m=2000.0, detour_s=900.0):
    """One alert per collision, deadlock or near-miss (plus one per jam-limit diversion episode), most severe first.
    Each: dict(t, level, kind, headline, action, detail). `action` is the instruction shown in bold.
    diversions: Sim.diversions rows (t, vid, vtype, dir, jam_m, standoff_m)."""
    from ghat.cot import diversion_chain   # local import: keeps this module light
    out = []
    groups = {}
    for r in diversions or []:                      # one alert per (direction, stand-off position)
        groups.setdefault((r["dir"], r["standoff_m"]), []).append(r)
    for (d, at), rs in groups.items():
        names = ", ".join(_name(veh, r["vid"]) for r in rs)
        out.append(dict(t=float(rs[0]["t"]), level=2, kind="diversion",
                        headline=f"JAM OVER {jam_limit_m / 1000:g} KM behind the stand-off at km {at / 1000:.2f}",
                        action="TAKE THE DIVERSION: do not enter this ghat road, use the other route.",
                        detail=f"{len(rs)} vehicle(s) still waiting to enter were told to divert before entering: {names}. "
                               + "Why: " + " ".join(diversion_chain(rs[0], jam_limit_m, detour_s, _name(veh, rs[0]["vid"])))))
    for m in meet.itertuples():
        a, b = _name(veh, m.a), _name(veh, m.b)
        where = f"km {m.s_m / 1000:.2f}"
        yielder = getattr(m, "yielder", None)
        has_y = yielder is not None and not _isnan(yielder) and yielder >= 0
        if m.collision:
            warned = bool(getattr(m, "warned_before", False))
            tc = getattr(m, "t_contact", math.nan)
            lead = (tc - m.t) if warned and not _isnan(tc) else None
            why = (f"Both drivers were warned {lead:.0f} s before contact, but could not stop in time."
                   if lead is not None else "Neither driver had been warned before contact.")
            out.append(dict(t=float(m.t if _isnan(tc) else tc), level=3, kind="collision",
                            headline=f"COLLISION at {where}",
                            action="NO VEHICLE SHOULD MOVE until the road is cleared.",
                            detail=f"{a} and {b} collided. {why}"))
        if m.deadlock or not _isnan(getattr(m, "t_deadlock_warn", math.nan)):
            tw, td = getattr(m, "t_deadlock_warn", math.nan), getattr(m, "t_deadlock", math.nan)
            done = bool(m.deadlock)
            out.append(dict(t=float(tw if not _isnan(tw) else td), level=2,
                            kind="deadlock" if done else "deadlock_warning",
                            headline=("DEADLOCK" if done else "DEADLOCK WARNING") + f" at {where}",
                            action="HOLD POSITION: nobody should force through or reverse blindly.",
                            detail=f"{a} and {b} have been stuck facing each other"
                                   + (" and the stand-off was cleared by creeping past one at a time."
                                      if done else ".")))
        elif m.near_miss and not m.collision:
            if has_y:
                act = f"{_name(veh, yielder)} should pull into the pull-out; the other vehicle continues slowly."
            else:
                act = "Both vehicles slow down; the one with a pull-out behind it should wait there."
            out.append(dict(t=float(m.t), level=1, kind="near_miss", headline=f"CLOSE CALL at {where}",
                            action=act, detail=f"{a} and {b} met with less room than their stopping distance."))
    out.sort(key=lambda r: (-r["level"], r["t"]))
    return out


def driver_warnings(meet, veh):
    """Warnings a V2V/RSU system would send to the drivers BEFORE the vehicles meet.
    One per warned meeting: how far apart the vehicles are when the first driver is told, how fast they close,
    the time left, and what to do. Returns dicts sorted by time. Empty when no radio warnings exist (no v2v mode)."""
    out = []
    if "warned_before" not in meet:
        return out
    for m in meet[meet.warned_before.astype(bool)].itertuples():
        a, b = _name(veh, m.a), _name(veh, m.b)
        gap = float(m.gap_m)
        close = float(getattr(m, "closing_mps", math.nan))
        ttc = gap / close if close and not math.isnan(close) and close > 0.5 else math.nan
        speed = f", closing at {close * 3.6:.0f} km/h" if not math.isnan(ttc) else ""
        left = f" About {ttc:.0f} s to contact." if not math.isnan(ttc) else ""
        yielder = getattr(m, "yielder", None)
        has_y = yielder is not None and not _isnan(yielder) and yielder >= 0
        act = (f"{_name(veh, yielder)} should get into the pull-out; the other vehicle slows down."
               if has_y else "Both drivers slow down now and be ready to stop.")
        if m.collision:
            outcome = "Outcome: the vehicles still collided."
        elif m.near_miss:
            outcome = "Outcome: avoided, but only just (near-miss)."
        else:
            outcome = "Outcome: avoided safely."
        need = float(getattr(m, "stop_sum_m", math.nan))
        late = (not math.isnan(need)) and gap < need
        if late:
            left += f" Too late to stop in time: the two vehicles together need about {need:.0f} m."
        end = float(m.t) + (ttc if not math.isnan(ttc) else 30.0)
        out.append(dict(t=float(m.t), t_end=end, gap_m=gap, ttc_s=ttc,
                        headline=f"COLLISION MAY OCCUR IN {gap:.0f} m",
                        message=f"Warning to {a} and {b}: the vehicles are {gap:.0f} m apart{speed}.{left}",
                        action=act, outcome=outcome, blind=bool(m.blind), too_late=bool(late)))
    out.sort(key=lambda r: r["t"])
    return out
