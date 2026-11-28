"""Meeting dataset: simulator snapshots labelled by counterfactual replay.
SIMULATOR LABELS UNDER ASSUMED PARAMETERS, NOT REAL TRAFFIC.

At each meeting (two opposing vehicles about to make the yield decision, gap <= meet_gap_m) the whole
simulator state is copied. Each candidate action
    A_ahead / A_behind / B_ahead / B_behind   (A = the uphill vehicle, B = the downhill one;
                                               ahead = nearest feasible pull-out forward,
                                               behind = nearest feasible pull-out by reversing, road ends count)
is forced on a copy, which runs until the two vehicles have passed each other; then all copies run on to
the same end time so their costs cover the same window. Every copy sees the same random arrivals.
    cost = 1000 * collisions + 100 * near_misses + waiting seconds (all vehicles, vs free-flow travel)
Label = cheapest action (ties -> first in ACTIONS). priority.yaml is NOT used for labels; its choice is
stored in prio_action only as a baseline for comparison.
"""
import copy
import math

import numpy as np

from ghat.priority import Priority, load_rules
from ghat.sim import Sim

ACTIONS = ("A_ahead", "A_behind", "B_ahead", "B_behind")
W_COLLISION, W_NEAR_MISS = 1000.0, 100.0


class DatasetSim(Sim):
    """Sim that snapshots meetings before the yield decision and can force a decision on a copy."""

    def __init__(self, road, pullouts, params=None, schedule=None, meet_gap_m=300.0, horizon_s=900.0):
        super().__init__(road, pullouts, params, schedule)
        self.meet_gap_m, self.horizon_s = meet_gap_m, horizon_s
        self.collect, self.forced, self.labelled, self.rows = True, {}, set(), []
        self.prio = Priority(load_rules(self.p.priority_file))
        self.road_id = ""
        self.replay_seed = None
        self._static = None
        self.track_every_s = 1e12
        self._cum = {k: _cum_time(self.road.s, self.prof[k]) for k in self.prof}

    # ----- decision hooks -----
    def ready_to_decide(self, a, b):
        """As Sim, but a meeting is only decided once the gap is below meet_gap_m."""
        return super().ready_to_decide(a, b) and self.gap(a, b) <= self.meet_gap_m

    def rule(self, a, b):
        f = self.forced.get(self.key(a, b))
        if f is None:
            return super().rule(a, b)
        y = a if a.vid == f[0] else b
        po = next(p for p in self.po if p["id"] == f[1])
        return y, po, f[2]

    def will_decide(self, a, b):
        """Same conditions as Sim._decide, without side effects."""
        k, rec = self.key(a, b), self.meetings.get(self.key(a, b))
        return (k not in self.squeeze and (rec is None or rec["yielder"] is None)
                and a.state == "drive" and b.state == "drive"
                and a.vid in b.aware and b.vid in a.aware and self.ready_to_decide(a, b))

    def _before_decide(self, ctx, i):
        if not self.collect:
            return
        v, o = ctx["pairs"][i]
        k = self.key(v, o)
        if k in self.labelled or not self.will_decide(v, o):
            return
        self.labelled.add(k)
        A, B = (v, o) if v.dir == self.up_dir else (o, v)
        acts = candidate_actions(self, A, B)
        if not acts:
            return
        row = features(self, A, B)
        row["sim_default_action"] = action_name(self.rule(A, B), A)
        row["prio_action"] = action_name(self.prio.choose(self, A, B), A)
        row.update(label_by_counterfactual(self, ctx, i, A, B, acts))
        self.rows.append(row)

    # ----- copies -----
    def _memo(self):
        """Read-only parts shared (not copied) between snapshot copies."""
        if self._static is None:
            self._static = [self.road, self.p, self.prof, self.cprof, self.free_s, self.rsu, self.blind_cum,
                            self.prio, self._cum]
        return {id(x): x for x in self._static}

    def clone(self, ctx):
        memo = self._memo()
        rows, self.rows = self.rows, []
        try:
            return copy.deepcopy((self, ctx), memo)
        finally:
            self.rows = rows

    def delay(self, t_end, pos0, t0):
        """Total waiting seconds from t0 to t_end of every vehicle not finished at t0:
        elapsed time minus free-flow time for the net distance covered (reversing counts against you)."""
        tot = 0.0
        for v in self.vehicles:
            if v.vid in pos0:
                x0, ts = pos0[v.vid], t0
            elif v.t_arrive <= t_end:
                x0, ts = (0.0 if v.dir == 1 else self.L), v.t_arrive
            else:
                continue
            te = min(v.t_exit, t_end) if v.state == "done" else t_end
            c = self._cum[(v.vtype, v.dir)]
            free = v.dir * (np.interp(v.pos, self.road.s, c) - np.interp(x0, self.road.s, c))
            tot += (te - ts) - free
        return tot


def _cum_time(s, prof):
    """c[i] = free-flow time from s[0] to s[i] at this profile (direction handled by sign in delay())."""
    seg = np.diff(s, prepend=s[0])
    return np.concatenate([[0.0], np.cumsum(seg[1:] / np.maximum(prof[:-1], 0.1))])


def candidate_actions(sim, A, B):
    """{action: (yielder vid, pull-out id, reverse?)} for feasible actions only."""
    out = {}
    for tag, y, o in (("A", A, B), ("B", B, A)):
        opts = sim.options(y, o)
        for side, rev in (("ahead", False), ("behind", True)):
            c = [(cost, po["id"]) for cost, po, r in opts if r == rev]
            if c:
                out[f"{tag}_{side}"] = (y.vid, min(c)[1], rev)
    return out


def action_name(choice, A):
    if choice is None:
        return ""
    y, _, rev = choice
    return f"{'A' if y is A else 'B'}_{'behind' if rev else 'ahead'}"


def _passed(sim, a, b):
    return a.state == "done" or b.state == "done" or sim.gap(a, b) <= -(a.length + b.length)


def _near_misses(sim, found):
    """Opposing pairs both driving towards each other closer than their summed stopping distances."""
    sd = lambda x: x.v * sim.p.reaction_s + x.v ** 2 / (2 * sim.b_max)
    lane = [v for v in sim.lane() if v.state == "drive"]
    for a in lane:
        if a.dir != 1:
            continue
        for b in lane:
            if b.dir == -1 and sim.key(a, b) not in sim.squeeze:
                g = sim.gap(a, b)
                if 0 <= g < sd(a) + sd(b) and a.v + b.v > 0.1:
                    found.add(sim.key(a, b))


def label_by_counterfactual(sim, ctx, i, A, B, acts):
    t0 = sim.t
    pos0 = {v.vid: v.pos for v in sim.vehicles if v.state != "done"}
    coll0 = {k for k, r in sim.meetings.items() if r["collision"]}
    snap = sim.clone(ctx)
    runs = {}
    for name in ACTIONS:
        if name not in acts:
            continue
        c, cctx = copy.deepcopy(snap, sim._memo())
        c.collect = False
        if sim.replay_seed is not None:     # stability check: a different random future (same for every action)
            c.rng = np.random.default_rng([sim.p.seed, sim.replay_seed])
        c.forced[sim.key(A, B)] = acts[name]
        a, b = (next(v for v in c.vehicles if v.vid == x.vid) for x in (A, B))
        nm = set()
        c._act(cctx, i)
        _near_misses(c, nm)
        while not _passed(c, a, b) and c.t < t0 + sim.horizon_s:
            c.step()
            _near_misses(c, nm)
        runs[name] = (c, nm, c.t)
    t_end = max(r[2] for r in runs.values())
    out = {}
    for name in ACTIONS:
        if name not in runs:
            out.update({f"feasible_{name}": 0, f"cost_{name}": math.nan, f"wait_{name}": math.nan,
                        f"collisions_{name}": math.nan, f"near_misses_{name}": math.nan,
                        f"pullout_{name}": math.nan, f"resolve_s_{name}": math.nan})
            continue
        c, nm, t_res = runs[name]
        while c.t < t_end - 1e-9:
            c.step()
            _near_misses(c, nm)
        n_coll = len({k for k, r in c.meetings.items() if r["collision"]} - coll0)
        n_nm = len(nm)
        wait = c.delay(t_end, pos0, t0)
        out.update({f"feasible_{name}": 1, f"cost_{name}": round(W_COLLISION * n_coll + W_NEAR_MISS * n_nm + wait, 3),
                    f"wait_{name}": round(wait, 3), f"collisions_{name}": n_coll, f"near_misses_{name}": n_nm,
                    f"pullout_{name}": acts[name][1], f"resolve_s_{name}": round(t_res - t0, 1)})
    costs = [(out[f"cost_{n}"], j, n) for j, n in enumerate(ACTIONS) if n in runs]
    out["label_cost"], _, out["label"] = min(costs)
    out["best_actions"] = "|".join(n for c_, _, n in costs if abs(c_ - out["label_cost"]) <= 1e-6)
    out["n_actions"] = len(runs)
    out["window_s"] = round(t_end - t0, 1)
    return out


# ---------- features ----------
def _nearest_po(sim, v, ahead):
    """(distance m, length m) to nearest pull-out usable by v (free, long enough) ahead of / behind it."""
    best = (math.nan, math.nan)
    for po in sim.po:
        if not sim.usable(v, po) or (ahead and po["end"]):
            continue
        d = (sim.target_pos(v, po) - v.pos) * v.dir
        if (d > 0) == ahead and d != 0:
            d = abs(d)
            if math.isnan(best[0]) or d < best[0]:
                best = (d, po["length"])
    return best


def _queue(sim, v):
    """Same-direction vehicles behind v on the road plus those waiting to enter on its side."""
    on_road = sum(1 for w in sim.lane() if w.dir == v.dir and w is not v and (v.pos - w.pos) * v.dir > 0)
    return on_road + len(sim.queues[v.dir])


def _rsu(sim, x):
    return bool(len(sim.rsu) and np.any(np.abs(sim.rsu - x) <= sim.p.rsu_range_m))


def features(sim, A, B):
    r = sim.road
    ia, ib = int(r.idx(A.pos)), int(r.idx(B.pos))
    lo, hi = sorted((ia, ib))
    mid = int(r.idx((A.pos + B.pos) / 2))
    row = dict(road=sim.road_id, seed=sim.p.seed, t_s=sim.t, a_vid=A.vid, b_vid=B.vid,
               a_type=A.vtype, b_type=B.vtype, a_heavy=int(A.heavy), b_heavy=int(B.heavy),
               a_speed=round(A.v, 3), b_speed=round(B.v, 3),
               a_pos=round(A.pos, 1), b_pos=round(B.pos, 1), road_len=round(sim.L, 1),
               gap_m=round(sim.gap(A, B), 2), a_vis=round(sim.vis(A), 1), b_vis=round(sim.vis(B), 1),
               a_grad=round(A.dir * r.gradient[ia], 3), b_grad=round(B.dir * r.gradient[ib], 3),
               curv_mid=round(float(r.curvature[mid]), 5), curv_max=round(float(r.curvature[lo:hi + 1].max()), 5),
               blind_mid=int(r.blind[mid]), blind_between=int(r.blind[lo:hi + 1].any()),
               a_blind=int(r.blind[ia]), b_blind=int(r.blind[ib]))
    for tag, v in (("a", A), ("b", B)):
        for side, ahead in (("ahead", True), ("behind", False)):
            d, ln = _nearest_po(sim, v, ahead)
            row[f"{tag}_po_{side}_m"] = round(d, 1) if not math.isnan(d) else d
            row[f"{tag}_po_{side}_len"] = ln
        row[f"{tag}_rsu"] = int(_rsu(sim, v.pos))
        row[f"{tag}_queue"] = _queue(sim, v)
        row[f"{tag}_convoy"] = Priority.convoy(sim, v, 40)
    row["rsu_link"] = int(bool(len(sim.rsu)) and bool(np.any((np.abs(sim.rsu - A.pos) <= sim.p.rsu_range_m)
                                                            & (np.abs(sim.rsu - B.pos) <= sim.p.rsu_range_m))))
    return row


def generate(road, pullouts, params, road_id="", meet_gap_m=300.0, horizon_s=900.0, max_meetings=None):
    """Run one simulation and return the list of labelled meeting rows."""
    sim = DatasetSim(road, pullouts, params, meet_gap_m=meet_gap_m, horizon_s=horizon_s)
    sim.road_id = road_id
    n = int(round(sim.p.duration_s / sim.p.dt))
    for _ in range(n):
        sim.step()
        if max_meetings and len(sim.rows) >= max_meetings:
            break
    return sim.rows
