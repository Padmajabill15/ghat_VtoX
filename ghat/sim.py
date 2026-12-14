"""One-lane, two-way ghat road simulator (pure Python, fixed time step, fixed seed).

Modes (SimParams.mode):
  no_warning  a driver knows about an oncoming vehicle only when the gap is less than the visible distance.
  cautious    as no_warning, but drivers slow before blind bends so they could stop within
              cautious_share of the visible distance.
  v2v_no_rsu  + V2V radio: known if gap <= v2v_range_m and no blind segment lies between the two vehicles.
  v2v_rsu     + roadside units at rsu_s: two vehicles both within rsu_range_m of one RSU know about each other.
In v2v modes a warned driver slows to the cautious speed and the yield decision is made early (no need
to meet face to face). Every parameter below is ASSUMED, not measured.

Simplifications (say these out loud when quoting results):
- Vehicles are points with a length on a 1-D road; no overtaking.
- A pull-out holds one vehicle; trucks/buses need pull-outs >= heavy_min_pullout_m. The two road ends act
  as unlimited bays a vehicle can reverse out to.
- Two-wheelers squeeze past oncoming traffic at low speed instead of needing a pull-out, and pull aside
  so they never block a vehicle that is reversing.
- A stand-off where nobody moves for deadlock_s is counted as a deadlock and then cleared by both
  vehicles creeping past each other (stands in for real-world negotiation / shoulder use).
- Jam limit: a stand-off starts when two facing vehicles have both stood still for jam_after_s. All vehicles
  behind it in the lane form the jam. A vehicle that has not yet entered and would join the jam more than
  jam_limit_m (default 2 km) behind the stand-off is told to take a diversion and never enters (state
  "diverted"). Each joining vehicle adds its length + jam_spacing_m. A diverted vehicle's wait is the time it
  stood at the entrance plus detour_s, the ASSUMED extra time of the other route.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ghat.priority import Priority, load_rules

G = 9.81

# p = share of traffic. All values assumed.
VTYPES = {
    "car":         dict(length=4.5,  vmax_kmh=30, a_max=1.5, grade_k=0.01, heavy=False, p=0.45),
    "two_wheeler": dict(length=2.0,  vmax_kmh=30, a_max=2.0, grade_k=0.01, heavy=False, p=0.30),
    "truck":       dict(length=10.0, vmax_kmh=25, a_max=0.6, grade_k=0.05, heavy=True,  p=0.10),
    "bus":         dict(length=11.0, vmax_kmh=25, a_max=0.7, grade_k=0.04, heavy=True,  p=0.13),
    "ambulance":   dict(length=5.5,  vmax_kmh=30, a_max=1.8, grade_k=0.01, heavy=False, p=0.02),
}


@dataclass
class SimParams:
    dt: float = 0.5
    seed: int = 1
    duration_s: float = 3600.0
    arrival_rate_vph: float = 20.0     # per direction (each end)
    speed_kmh: float = 30.0            # speed limit on top of type max
    reaction_s: float = 2.5
    friction: float = 0.38             # emergency braking = friction * g
    comfort_decel: float = 1.5         # m/s^2, planned braking
    lateral_acc: float = 1.5           # m/s^2 on bends -> v = sqrt(a * R)
    reverse_speed: float = 1.5         # m/s
    heavy_min_pullout_m: float = 20.0
    deadlock_s: float = 180.0
    deadlock_warn_s: float = 60.0      # stand-off this long -> deadlock WARNING (before the deadlock itself)
    jam_limit_m: float = 2000.0        # deadlock jam limit: arrivals beyond this far behind a stand-off are diverted (0 = off)
    jam_spacing_m: float = 7.5         # gap per queued vehicle when measuring the jam at the entrance, ASSUMED
    jam_after_s: float = 10.0          # two facing vehicles both still this long = stand-off (jam limit starts)
    detour_s: float = 900.0            # extra trip time of the diversion route vs this ghat road, ASSUMED (15 min)
    creep_mps: float = 1.0             # speed when clearing a deadlock
    squeeze_kmh: float = 10.0          # two-wheeler passing speed
    two_wheeler_squeeze: bool = True
    margin_m: float = 5.0
    mode: str = "no_warning"
    cautious_share: float = 0.5        # cautious: stop within this share of visible distance
    v2v_range_m: float = 300.0
    min_warn_m: float = 0.0            # v2v modes: drivers are warned at least this far apart (0 = off); a design target, ASSUMED
    queue_gap_m: float = 0.0           # v2v relay: a warned vehicle forwards it to the same-direction vehicle behind it within this gap (0 = off)
    radio_blind_tol_m: float = 0.0     # direct V2V still links through up to this much blind road between the vehicles (0 = strict)
    p_loss: float = 0.0                # v2v modes: chance a radio beacon is lost each step (0 = perfect link)
    delay_s: float = 0.0               # v2v modes: radio latency before a received warning is acted on
    hop_delay_s: float = 0.0           # extra latency per relay hop down a queue
    rsu_s: tuple = ()                  # RSU positions along the road, m
    rsu_range_m: float = 300.0
    priority: bool = False             # use priority.yaml rules for who yields
    priority_file: str | None = None   # default: <project>/priority.yaml
    vis_cap_m: float | None = None     # fog: sight never longer than this (weather option)
    who_yields: str = "default"        # "default" (simulator / priority.yaml) or "rule2" (ghat.explain.decide)
    surface: tuple = ()                # ((s_start_m, s_end_m, kind), ...) gravel/mud/...: lower grip + speed cap (ghat/conditions.py)
    safe_speed: bool = False           # drive to the conditions: every driver stays slow enough to stop within sight
    lookahead: bool = False            # stop a deadlock before it happens: wait at a pull-out before a one-lane stretch
    entry_turns: bool = False          # stop deadlocks at the entrances: enter only when no oncoming vehicle is on the road
    turn_s: float = 120.0              # entry_turns: the other end gets its turn once its first vehicle waited this long
    ambulance_priority: bool = False   # ambulance anywhere in a queue goes first: front of the entrance queue, vehicles ahead
                                       # pull in to let it pass, oncoming vehicles wait in a pull-out, the far end holds entries
    amb_notify_m: float = 800.0        # ambulance priority: vehicles within this distance are told (siren V2X broadcast), ASSUMED
    lookahead_net: bool = True         # look-ahead: roadside units share what they see (networked RSUs), ASSUMED
    route_aware: bool = False          # divert at the entrance when the other route is expected to be faster
    alt_route_s: float | None = None   # other route's trip time (s); None -> this road's car free time + detour_s
    mix: dict = field(default_factory=lambda: {k: v["p"] for k, v in VTYPES.items()})


@dataclass
class Vehicle:
    vid: int
    vtype: str
    dir: int                   # +1 = towards increasing s, -1 = decreasing
    t_arrive: float
    pos: float                 # front of vehicle, m
    length: float
    a_max: float
    heavy: bool
    v: float = 0.0
    state: str = "queue"       # queue / drive / to_pullout / in_pullout / done / diverted
    target: dict | None = None
    reverse: bool = False
    t_enter: float = math.nan
    t_exit: float = math.nan
    t_divert: float = math.nan
    detour_extra: float = math.nan   # route-aware diversion: extra trip time of the chosen other route (s)
    amb_wait: int | None = None      # ambulance priority: waiting in a pull-out until this ambulance has passed
    last_move: float = 0.0
    aware: dict = field(default_factory=dict)   # oncoming vid -> time first known


MODES = ("no_warning", "cautious", "v2v_no_rsu", "v2v_rsu")


class Sim:

    def __init__(self, road, pullouts, params=None, schedule=None):
        self.road, self.p = road, params or SimParams()
        self.rng = np.random.default_rng(self.p.seed)
        self.L = road.length
        z = road.df["z_m"].to_numpy() if "z_m" in road.df else np.zeros(2)
        self.up_dir = 1 if z[-1] >= z[0] else -1
        self.b_max = self.p.friction * G
        from ghat.conditions import cap_array, grip_array     # surface + weather (no surface -> constant grip)
        self.mu = grip_array(road.s, self.p.surface, self.p.friction)
        self.b_arr = self.mu * G
        self.cap = cap_array(road.s, self.p.surface)
        self.lookahead_log, self.route_log, self._cumt = [], [], {}
        self.amb_log, self._amb_told = [], set()
        self.po = [dict(id=int(r.id), a=float(r.s_start_m), b=float(r.s_end_m), length=float(r.length_m),
                        occ=None, end=False, left_of=self._left_of(r)) for r in pullouts.itertuples()]
        self.po += [dict(id=-1, a=-50.0, b=0.0, length=50.0, occ=None, end=True),
                    dict(id=-2, a=self.L, b=self.L + 50.0, length=50.0, occ=None, end=True)]
        if self.p.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.p.who_yields not in ("default", "rule2"):
            raise ValueError("who_yields must be 'default' or 'rule2'")
        self.mode = self.p.mode + ("+priority" if self.p.priority else "") + ("+rule2" if self.p.who_yields == "rule2" else "")
        self.priority = Priority(load_rules(self.p.priority_file)) if self.p.priority else None
        self.v2v = self.p.mode.startswith("v2v")
        self.rsu = np.array(self.p.rsu_s if self.p.mode == "v2v_rsu" else (), float)
        self.blind_cum = np.concatenate([[0], np.cumsum(road.blind)])
        normal = {(t, d): self._profile(t, d) for t in VTYPES for d in (1, -1)}
        self.cprof = {(t, d): self._profile(t, d, cautious=True) for t in VTYPES for d in (1, -1)}
        self.free_s = {k: float(np.sum(5.0 / v)) for k, v in normal.items()}   # wait is measured vs normal
        self.prof = self.cprof if self.p.mode == "cautious" else normal
        self.vehicles, self.queues, self.meetings, self.squeeze = [], {1: [], -1: []}, {}, {}
        self.use_schedule = schedule is not None      # [(t, dir, vtype)] replaces Poisson arrivals
        self.schedule = sorted(schedule or [])
        self.t, self._next = 0.0, 0
        self.track = []                                # (t, vid, dir, pos) every track_every_s, for plots
        self.track_every_s = 5.0
        self.rng_radio = np.random.default_rng(self.p.seed + 7919)   # separate stream: traffic is unchanged by loss
        self._due, self._qhops = {}, {}                  # (v, o) -> time a received warning takes effect; vid -> relay hops
        self.relays, self._qextra = [], {}             # queue relay: (t, follower, head, extra_m); vid -> metres behind queue head
        self.diversions, self._standoff = [], {}       # jam-limit diversions; stand-off key -> (a, b)
        self.holds, self._held = [], set()             # entry holds: vehicles told to wait at a road end (min_warn_m)

    # ---------- set-up ----------
    def _profile(self, vtype, d, cautious=False):
        """Max speed per segment for this type/direction, slowing early (comfort_decel) before bends.
        cautious: also low enough to stop (reaction + braking) within cautious_share of the visible distance."""
        vt, r, p = VTYPES[vtype], self.road, self.p
        vmax = min(vt["vmax_kmh"], p.speed_kmh) / 3.6
        v_curve = np.sqrt(p.lateral_acc / np.maximum(r.curvature, 1e-9))
        v_grade = vmax * np.clip(1 - vt["grade_k"] * np.maximum(d * r.gradient, 0), 0.3, 1)
        prof = np.minimum(np.minimum(np.minimum(v_curve, v_grade), vmax), self.cap)
        vis, b, tr = (r.vis_fwd if d == 1 else r.vis_bwd), self.b_arr, p.reaction_s
        if p.vis_cap_m is not None and (cautious or p.safe_speed):
            vis = np.minimum(vis, p.vis_cap_m)
        if cautious:
            prof = np.minimum(prof, b * (-tr + np.sqrt(tr ** 2 + 2 * p.cautious_share * vis / b)))
        if p.safe_speed:                                  # drive to the conditions: stop within sight
            prof = np.minimum(prof, b * (-tr + np.sqrt(tr ** 2 + 2 * vis / b)))
        n, step = len(prof), 2 * p.comfort_decel * 5.0
        for i in (range(n - 2, -1, -1) if d == 1 else range(1, n)):
            prof[i] = min(prof[i], math.sqrt(prof[i + d] ** 2 + step))
        return prof

    @staticmethod
    def _left_of(r):
        """keep_left: the direction (+1/-1) for which this pull-out is on the driver's LEFT. Real sides are unknown:
        a 'left_of' column is used if present, otherwise ASSUMED alternating (odd id = left of +1 traffic)."""
        v = getattr(r, "left_of", None)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            return int(v)
        return 1 if int(r.id) % 2 else -1

    def _new_vehicle(self, d, vtype):
        vt = VTYPES[vtype]
        v = Vehicle(self._next, vtype, d, self.t, 0.0 if d == 1 else self.L, vt["length"], vt["a_max"], vt["heavy"])
        self._next += 1
        self.queues[d].append(v)
        self.vehicles.append(v)

    # ---------- helpers ----------
    @staticmethod
    def gap(a, b):
        """Front-to-front distance from a towards b along a's direction."""
        return (b.pos - a.pos) * a.dir

    @staticmethod
    def rear(v):
        return v.pos - v.dir * v.length

    @staticmethod
    def key(a, b):
        return (min(a.vid, b.vid), max(a.vid, b.vid))

    def vis(self, v):
        i = self.road.idx(v.pos)
        d = float(self.road.vis_fwd[i] if v.dir == 1 else self.road.vis_bwd[i])
        return d if self.p.vis_cap_m is None else min(d, self.p.vis_cap_m)

    def knows(self, v, o, gap):
        """Does v know about oncoming o? Sight always; radio / RSU in v2v modes."""
        if gap <= self.vis(v):
            return True
        if not self.v2v:
            return False
        if self.p.min_warn_m and gap <= self.p.min_warn_m + self._qextra.get(v.vid, 0.0):
            return True
        if gap <= self.p.v2v_range_m and self.radio_clear(v.pos, o.pos):
            return True
        return bool(np.any((np.abs(self.rsu - v.pos) <= self.p.rsu_range_m) &
                           (np.abs(self.rsu - o.pos) <= self.p.rsu_range_m)))

    def learns(self, v, o, gap):
        """knows() plus the radio model: a radio warning can be lost (p_loss) and takes delay_s (+ hop_delay_s per relay hop).
        Sight is instant. With p_loss = delay_s = hop_delay_s = 0 this is exactly knows()."""
        if gap <= self.vis(v):
            return True
        if not self.knows(v, o, gap):
            self._due.pop((v.vid, o.vid), None)
            return False
        p = self.p
        if not (p.p_loss or p.delay_s or p.hop_delay_s):
            return True
        key = (v.vid, o.vid)
        due = self._due.get(key)
        if due is None:
            if p.p_loss and self.rng_radio.random() < p.p_loss:
                return False
            hops = self._qhops.get(v.vid, 0) if gap > p.min_warn_m else 0
            due = self._due[key] = self.t + p.delay_s + p.hop_delay_s * hops
        return self.t >= due

    def radio_clear(self, x1, x2):
        """Direct V2V link: blocked if any blind segment lies between the two positions."""
        i, j = sorted((int(self.road.idx(x1)), int(self.road.idx(x2))))
        ds = float(self.road.s[1] - self.road.s[0]) if len(self.road.s) > 1 else 1.0
        return (self.blind_cum[j + 1] - self.blind_cum[i]) * ds <= self.p.radio_blind_tol_m

    def lane(self):
        return [v for v in self.vehicles if v.state in ("drive", "to_pullout")]

    def opposing_ahead(self, v, lane):
        """Oncoming vehicles ahead of v, nearest first (includes ones squeezing past right now)."""
        ws = [(self.gap(v, w), w.vid, w) for w in lane
              if w.dir != v.dir and self.gap(v, w) > -(v.length + w.length)]
        return [w for _, _, w in sorted(ws, key=lambda x: (x[0], x[1]))]

    def leader(self, v, lane):
        best, bg = None, math.inf
        for w in lane:
            if w.dir == v.dir and w is not v:
                g = self.gap(v, w)
                if 0 < g < bg:
                    best, bg = w, g
        return best

    def target_pos(self, v, po):
        return po["b"] if v.dir == 1 else po["a"]

    def usable(self, v, po):
        if po["end"]:
            return True
        if po["occ"] is not None or po["length"] < v.length:
            return False
        return not v.heavy or po["length"] >= self.p.heavy_min_pullout_m

    def reverse_clear(self, v, tgt):
        rear_at_tgt = tgt - v.dir * v.length
        for w in self.lane():
            if (w.dir == v.dir and w is not v and w.vtype != "two_wheeler"
                    and (v.pos - w.pos) * v.dir > 0 and (w.pos - rear_at_tgt) * v.dir > 0):
                return False
        return True

    # ---------- meeting bookkeeping ----------
    def _meeting(self, a, b):
        k = self.key(a, b)
        if k in self.meetings:
            return self.meetings[k]
        g, mid = self.gap(a, b), (a.pos + b.pos) / 2
        bm = float(self.b_arr[self.road.idx(mid)])
        sd = lambda x: x.v * self.p.reaction_s + x.v ** 2 / (2 * bm)
        sq = self.p.two_wheeler_squeeze and "two_wheeler" in (a.vtype, b.vtype)
        rec = dict(t=self.t, s_m=mid, blind=bool(self.road.blind[self.road.idx(mid)]), gap_m=g,
                   stop_sum_m=sd(a) + sd(b), near_miss=bool(g < sd(a) + sd(b)), collision=False,
                   types=f"{a.vtype}/{b.vtype}", squeeze=sq, yielder=None, t_decide=math.nan, deadlock=False,
                   warned_before=bool(self.v2v and (a.vid in b.aware or b.vid in a.aware)), t_contact=math.nan,
                   t_deadlock_warn=math.nan, t_deadlock=math.nan, closing_mps=float(a.v + b.v))
        if sq:
            self.squeeze[k] = self.p.squeeze_kmh / 3.6
        self.meetings[k] = rec
        return rec

    # ---------- who yields ----------
    def options(self, y, o):
        """(cost_s, pull-out, reverse?) for y getting out of o's way."""
        out, p = [], self.p
        for po in self.po:
            if not self.usable(y, po):
                continue
            tgt = self.target_pos(y, po)
            ahead = (tgt - y.pos) * y.dir
            if ahead > 0:
                if po["end"]:
                    continue
                edge = po["b"] if o.dir == -1 else po["a"]       # pull-out edge on o's side
                room = (edge - o.pos) * o.dir - p.margin_m
                if room > o.v ** 2 / (2 * p.comfort_decel) and (o.pos - tgt) * y.dir > 0:
                    out.append((ahead / 3.0, po, False))
            elif self.reverse_clear(y, tgt):
                out.append((-ahead / p.reverse_speed, po, True))
        return out

    road_id = ""     # only used as a label in dataset rows

    def _rule2(self, a, b):
        """Rule v2 (ghat.explain.decide) on this meeting; feasible actions only by construction."""
        from ghat.dataset import candidate_actions, features    # lazy: dataset imports this module
        from ghat.explain import decide
        A, B = (a, b) if a.dir == self.up_dir else (b, a)
        acts = candidate_actions(self, A, B)
        if not acts:
            return None
        row = features(self, A, B)
        for n in ("A_ahead", "A_behind", "B_ahead", "B_behind"):
            row[f"feasible_{n}"] = int(n in acts)
        act = decide(row)
        if act is None or act not in acts:
            return None
        vid, po_id, rev = acts[act]
        return (A if A.vid == vid else B), next(p for p in self.po if p["id"] == po_id), rev

    def rule(self, a, b):
        """Default rule: whoever can clear fastest yields; ambulance last. priority=True uses priority.yaml.
        who_yields='rule2' uses ghat.explain.decide instead (priority=True still adds hold_at_entry)."""
        if self.p.who_yields == "rule2":
            return self._rule2(a, b)
        if self.priority:
            return self.priority.choose(self, a, b)
        cands = []
        for y, o in ((a, b), (b, a)):
            for cost, po, rev in self.options(y, o):
                cands.append((cost + (1e6 if y.vtype == "ambulance" else 0), y.vid, y, po, rev))
        if not cands:
            return None
        _, _, y, po, rev = min(cands, key=lambda c: (c[0], c[1]))
        return y, po, rev

    def ready_to_decide(self, a, b):
        """No radio: drivers sort it out face to face, once both have stopped.
        V2V: as soon as both are warned and past their reaction time."""
        if self.v2v:
            return self.t >= max(a.aware[b.vid], b.aware[a.vid]) + self.p.reaction_s
        return a.v < 0.1 and b.v < 0.1

    def _decide(self, a, b):
        k = self.key(a, b)
        rec = self._meeting(a, b)
        if k in self.squeeze or rec["yielder"] is not None or a.state != "drive" or b.state != "drive":
            return
        if a.vid not in b.aware or b.vid not in a.aware or not self.ready_to_decide(a, b):
            return
        choice = self.rule(a, b)
        if choice is None:
            return
        y, po, rev = choice
        y.state, y.target, y.reverse = "to_pullout", po, rev
        if not po["end"]:
            po["occ"] = y.vid
        rec["yielder"], rec["t_decide"] = y.vid, self.t

    def _deadlock(self, a, b):
        k = self.key(a, b)
        if k in self.squeeze:
            return
        stuck = self.t - max(a.last_move, b.last_move)
        if stuck >= self.p.jam_after_s and a.v < 0.1 and b.v < 0.1:
            self._standoff[k] = (a, b)                 # jam limit starts here, before the deadlock warning
        if stuck >= self.p.deadlock_warn_s and a.v < 0.1 and b.v < 0.1:
            rec0 = self._meeting(a, b)
            if math.isnan(rec0["t_deadlock_warn"]):
                rec0["t_deadlock_warn"] = self.t
        if stuck < self.p.deadlock_s:
            return
        rec = self._meeting(a, b)
        rec["deadlock"] = True
        rec["t_deadlock"] = self.t
        self.squeeze[k] = self.p.creep_mps
        for v in (a, b):
            if v.state == "to_pullout":
                self._release(v)
                v.state = "drive"

    def jam_lengths(self):
        """Per direction: how far back (m) the jam behind an active stand-off reaches.
        The jam = every vehicle of that direction behind the stand-off vehicle in the lane (they cannot get past).
        Returns {dir: (jam_m, standoff_pos_m)}; only directions with a stand-off appear."""
        lane = self.lane()
        live = {v.vid for v in lane}
        out = {}
        for k, (a, b) in list(self._standoff.items()):
            over = a.vid not in live or b.vid not in live or self.gap(a, b) < 0
            moving = k not in self.squeeze and (a.v >= 0.1 or b.v >= 0.1)   # resolved by yielding
            if over or moving:
                del self._standoff[k]
                continue
            for x in (a, b):
                d = x.dir
                behind = [w for w in lane if w.dir == d and (x.pos - w.pos) * d > 0]
                end = min((self.rear(w) * d for w in behind), default=self.rear(x) * d) * d
                jam = abs(x.pos - end)
                if jam > out.get(d, (-1, 0))[0]:
                    out[d] = (jam, x.pos)
        return out

    def wait_estimate(self, d):
        """Expected wait (s) at the entrance for direction d, from what the roadside units see. An ESTIMATE:
        fair turns -> until the last oncoming vehicle has left the road; stand-off -> until the deadlock is cleared
        (time left to the deadlock limit + creeping past the jam); else 0. Returns (seconds, reason)."""
        opp = [w for w in self.vehicles if w.dir != d and w.state in ("drive", "to_pullout", "in_pullout")
               and w.vtype != "two_wheeler"]
        if self.p.entry_turns and opp:
            far = max(opp, key=lambda w: self.eta(w, self.L if w.dir == 1 else 0.0))
            return self.eta(far, self.L if far.dir == 1 else 0.0), ("turns", far.vid)
        jl = self.jam_lengths().get(d) if self._standoff else None
        if jl:
            k = next((k for k, (a, b) in self._standoff.items() if d in (a.dir, b.dir)), None)
            a, b = self._standoff[k]
            stuck = self.t - max(a.last_move, b.last_move)
            return max(0.0, self.p.deadlock_s - stuck) + jl[0] / self.p.creep_mps, ("standoff", round(jl[1]))
        return 0.0, ("clear", None)

    def alt_time(self, vtype, d):
        """Other route's trip time for this vehicle type (s): alt_route_s for a car, scaled like this road's free times."""
        car = self.free_s[("car", d)]
        alt = self.p.alt_route_s if self.p.alt_route_s is not None else car + self.p.detour_s
        return alt * self.free_s[(vtype, d)] / car

    def _route(self):
        """Route-aware diversion: a waiting vehicle takes the other route when it is expected to be faster."""
        for d in (1, -1):
            if not self.queues[d]:
                continue
            base, why = self.wait_estimate(d)
            keep = []
            for k, v in enumerate(self.queues[d]):
                wait = base + 10.0 * k if base > 0 else 0.0      # +10 s per vehicle ahead in the queue, ASSUMED
                ghat = self.free_s[(v.vtype, d)] + wait
                other = self.alt_time(v.vtype, d)
                if wait > 0 and other < ghat:
                    v.state, v.t_divert = "diverted", self.t
                    v.detour_extra = other - self.free_s[(v.vtype, d)]
                    self.route_log.append(dict(t=self.t, vid=v.vid, vtype=v.vtype, dir=d, wait_s=wait, base_s=base,
                                               ahead=k, free_s=self.free_s[(v.vtype, d)], ghat_s=ghat, other_s=other,
                                               why=why[0], about=why[1]))
                else:
                    keep.append(v)
            self.queues[d] = keep

    def _divert(self):
        """Jam limit: a vehicle at the entrance that would join the jam more than jam_limit_m behind the
        stand-off is told to take the diversion and does not enter."""
        if not self.p.jam_limit_m or not self._standoff:
            return
        for d, (jam, at) in self.jam_lengths().items():
            reach, keep = jam, []
            for v in self.queues[d]:
                reach += v.length + self.p.jam_spacing_m
                if reach > self.p.jam_limit_m:
                    v.state, v.t_divert = "diverted", self.t
                    self.diversions.append(dict(t=self.t, vid=v.vid, vtype=v.vtype, dir=d,
                                                jam_m=round(float(reach), 1), standoff_m=round(float(at), 1)))
                else:
                    keep.append(v)
            self.queues[d] = keep

    def _release(self, v):
        if v.target is not None and not v.target["end"] and v.target["occ"] == v.vid:
            v.target["occ"] = None
        v.target, v.reverse = None, False

    # ---------- motion ----------
    def _move(self, v, o, lead, passing=()):
        p, dt = self.p, self.p.dt
        x0 = v.pos
        reversing = v.state == "to_pullout" and v.reverse
        if reversing and v.v <= 0.1:
            tgt = self.target_pos(v, v.target)
            room = math.inf
            for w in self.lane():
                if w.dir == v.dir and w is not v and w.vtype != "two_wheeler" and (v.pos - w.pos) * v.dir > 0:
                    room = min(room, (self.rear(v) - w.pos) * v.dir - 1.0)
            v.v = 0.0
            v.pos -= v.dir * min(p.reverse_speed * dt, max(room, 0.0), (v.pos - tgt) * v.dir)
            if abs(v.pos - tgt) < 0.01:
                self._enter_pullout(v)
        else:
            v_lim = self.prof[(v.vtype, v.dir)][self.road.idx(v.pos)]
            cons = []                                   # (distance to stop point, speed allowed there)
            if lead is not None:
                cons.append(((self.rear(lead) - v.pos) * v.dir - 2.0,
                             lead.v if lead.state == "drive" else 0.0))
            for w in passing:                          # squeeze past: slow down near them
                if w.vid in v.aware and self.t >= v.aware[w.vid] + p.reaction_s:
                    g, s = self.gap(v, w), self.squeeze[self.key(v, w)]
                    if g > 15.0:
                        cons.append((g - 15.0, s))
                    else:
                        v_lim = min(v_lim, s)
            if o is not None and o.vid in v.aware and (v.state == "drive" or reversing or v.amb_wait is not None):
                if self.t < v.aware[o.vid] + p.reaction_s:
                    v_lim = min(v_lim, v.v)             # still reacting: no new action yet
                else:
                    g = self.gap(v, o)
                    if g > self.vis(v):                 # warned but cannot see it yet: slow down
                        v_lim = min(v_lim, self.cprof[(v.vtype, v.dir)][self.road.idx(v.pos)])
                    if o.state == "to_pullout" and not o.reverse:
                        edge = o.target["b"] if v.dir == -1 else o.target["a"]
                        cons.append(((edge - v.pos) * v.dir - p.margin_m, 0.0))
                    elif o.state == "to_pullout":
                        cons.append((g - p.margin_m, 0.0))
                    else:
                        toward = o.v > 0.1
                        cons.append(((g - 2 * p.margin_m) / 2 if toward else g - p.margin_m, 0.0))
            if v.state == "to_pullout" and not reversing:
                cons.append(((self.target_pos(v, v.target) - v.pos) * v.dir, 0.0))
            for d, ve in cons:
                v_lim = min(v_lim, math.sqrt(ve ** 2 + 2 * p.comfort_decel * max(d, 0.0)) if d > 0.05 else 0.0)
            a = min(max((v_lim - v.v) / dt, -float(self.b_arr[self.road.idx(v.pos)])), v.a_max)
            v_new = max(v.v + a * dt, 0.0)
            v.pos += v.dir * (v.v + v_new) / 2 * dt
            v.v = v_new
            if v.state == "to_pullout" and not reversing and (self.target_pos(v, v.target) - v.pos) * v.dir <= 1.0:
                v.pos = self.target_pos(v, v.target)
                self._enter_pullout(v)
            elif (v.dir == 1 and v.pos >= self.L) or (v.dir == -1 and v.pos <= 0):
                v.state, v.t_exit = "done", self.t + dt
        if abs(v.pos - x0) > 0.01:
            v.last_move = self.t

    def _enter_pullout(self, v):
        v.state, v.v = "in_pullout", 0.0

    def _contacts(self):
        """Opposing vehicles whose fronts crossed without a squeeze = collision."""
        lane = self.lane()
        for a in lane:
            if a.dir != 1:
                continue
            for b in lane:
                if b.dir == -1 and -(a.length + b.length) < b.pos - a.pos < 0 and self.key(a, b) not in self.squeeze:
                    rec = self._meeting(a, b)
                    rec["collision"] = rec["near_miss"] = True
                    if math.isnan(rec["t_contact"]):
                        rec["t_contact"] = self.t
                    a.pos = b.pos = (a.pos + b.pos) / 2
                    a.v = b.v = 0.0
                    a.aware.setdefault(b.vid, self.t)
                    b.aware.setdefault(a.vid, self.t)

    def _amb_passed(self, v):
        a = next((w for w in self.vehicles if w.vid == v.amb_wait), None)
        if a is None or a.state not in ("drive", "to_pullout", "in_pullout"):
            return True
        if a.dir == v.dir:                                 # behind me: passed once its rear is ahead of my front
            return (self.rear(a) - v.pos) * v.dir > 2.0
        return self.gap(v, a) < -(v.length + a.length + 2.0)   # oncoming: passed once fully behind me

    def _resume(self):
        lane = self.lane()
        for v in [w for w in self.vehicles if w.state == "in_pullout"]:
            if v.amb_wait is not None:
                if not self._amb_passed(v):
                    continue
                v.amb_wait = None
            blocked = any(w.dir != v.dir and -(v.length + w.length + 2) < self.gap(v, w)
                          and (self.gap(v, w) < 0 or self.knows(v, w, self.gap(v, w))) for w in lane)
            blocked = blocked or any(
                w.dir == v.dir and (w.pos - self.rear(v)) * v.dir > -2 and (v.pos - self.rear(w)) * v.dir > -2
                for w in lane)
            if not blocked:
                self._release(v)
                v.state, v.last_move = "drive", self.t

    def _arrivals(self):
        if self.use_schedule:
            while self.schedule and self.schedule[0][0] <= self.t:
                _, d, vt = self.schedule.pop(0)
                self._new_vehicle(d, vt)
            return
        types = list(self.p.mix)
        probs = np.array([self.p.mix[k] for k in types], float)
        probs /= probs.sum()
        for d in (1, -1):
            for _ in range(self.rng.poisson(self.p.arrival_rate_vph * self.p.dt / 3600)):
                self._new_vehicle(d, types[self.rng.choice(len(types), p=probs)])

    def _entries(self):
        lane = self.lane()
        for d in (1, -1):
            if not self.queues[d]:
                continue
            v = self.queues[d][0]
            bay = self.po[-2] if d == 1 else self.po[-1]       # end bay this direction reverses into
            if any(w.state == "in_pullout" and w.target is bay for w in self.vehicles):
                continue
            if self.priority and self.v2v and self.priority.on("hold_at_entry") and any(
                    w.dir != d and self.knows(v, w, self.gap(v, w)) for w in lane if self.gap(v, w) >= 0):
                continue
            if self.p.ambulance_priority and v.vtype != "ambulance":
                amb = next((w for w in self.vehicles if w.vtype == "ambulance" and w.dir != d
                            and w.state in ("drive", "to_pullout", "in_pullout")), None)
                amb_q = next((w for w in self.queues[-d][:1] if w.vtype == "ambulance"), None) if self.p.entry_turns else None
                if amb is not None or amb_q is not None:
                    a_ = amb or amb_q
                    if (v.vid, "amb_entry", a_.vid) not in self._amb_told:
                        self._amb_told.add((v.vid, "amb_entry", a_.vid))
                        self.amb_log.append(dict(t=self.t, kind="entry_hold", vid=v.vid, amb=a_.vid, v_type=v.vtype,
                                                 amb_km=round(a_.pos / 1000, 2), amb_on_road=amb is not None))
                    continue
            if self.p.entry_turns and v.vtype != "two_wheeler":   # stop deadlocks at the entrance: fair one-way turns
                opp_on = [w for w in self.vehicles if w.dir != d and w.vtype != "two_wheeler"
                          and w.state in ("drive", "to_pullout", "in_pullout")]
                other = [w for w in self.queues[-d] if w.vtype != "two_wheeler"]
                turn = other[0] if other and self.t - other[0].t_arrive > self.p.turn_s and other[0].t_arrive < v.t_arrive else None
                if self.p.ambulance_priority and v.vtype == "ambulance" and (turn is None or turn.vtype != "ambulance"):
                    turn = None                                # the ambulance takes the next turn
                    moving = [w for w in opp_on if w.state != "in_pullout"]
                    free = [po for po in self.po if not po["end"] and po["occ"] is None]
                    if len(moving) <= len(free) and not any(w.vtype == "ambulance" for w in moving):
                        opp_on = []                            # every oncoming vehicle can wait in a free pull-out
                if opp_on or turn is not None:
                    if (v.vid, "entry") not in self._held:
                        self._held.add((v.vid, "entry"))
                        near = min(opp_on, key=lambda w: (w.pos - v.pos) * d) if opp_on else None
                        self.lookahead_log.append(dict(
                            t=self.t, vid=v.vid, kind="entry", v_type=v.vtype, n_on=len(opp_on),
                            wid=(near or turn).vid, w_type=(near or turn).vtype,
                            w_km=None if near is None else round(near.pos / 1000, 2),
                            turn_wait=None if turn is None else round(self.t - turn.t_arrive)))
                    continue
            if self.v2v and self.p.min_warn_m > 0:
                near = [w for w in lane if w.dir != d and 0 <= self.gap(v, w) <= self.p.min_warn_m]
                if near:                                       # warned before entering: wait until it has passed
                    for w in near:
                        if (v.vid, w.vid) not in self._held:
                            self._held.add((v.vid, w.vid))
                            self.holds.append(dict(t=self.t, vid=v.vid, other=w.vid, gap_m=float(self.gap(v, w))))
                    continue
            blocked = any((w.dir == d and (self.rear(w) - v.pos) * d < v.length + 5) or
                          (w.dir != d and (w.pos - v.pos) * d < 30) for w in lane)
            if not blocked:
                self.queues[d].pop(0)
                v.state, v.t_enter, v.last_move = "drive", self.t, self.t
                v.v = float(self.prof[(v.vtype, d)][self.road.idx(v.pos)])

    # ---------- main loop ----------
    def step(self):
        self._act(self._sense())

    def _queue_extra(self, lane, lead):
        """Relay chain: metres from each vehicle back to the head of its same-direction queue (hops <= queue_gap_m)."""
        out, self._qhops = {}, {}
        if not (self.v2v and self.p.min_warn_m > 0 and self.p.queue_gap_m > 0):
            return out
        by = {v.vid: v for v in lane}
        for v in sorted(lane, key=lambda x: -(x.pos * x.dir)):       # front-most first
            ld = lead.get(v.vid)
            if ld is not None and ld.vid in by:
                g = self.gap(v, ld)
                if g <= self.p.queue_gap_m:
                    out[v.vid] = out.get(ld.vid, 0.0) + g
                    self._qhops[v.vid] = self._qhops.get(ld.vid, 0) + 1
        return out

    def _sense(self):
        """First half of a step: arrivals, entries, awareness. Returns the context _act needs."""
        self._arrivals()
        if self.p.ambulance_priority:
            self._amb_queue()
        self._divert()
        if self.p.route_aware:
            self._route()
        self._entries()
        lane = self.lane()
        lead = {v.vid: self.leader(v, lane) for v in lane}
        opp, passing = {}, {}      # first oncoming vehicle that blocks / squeeze partners in front of it
        self._qextra = self._queue_extra(lane, lead)
        wide = self.v2v and self.p.min_warn_m > 0      # warn about ALL oncoming vehicles ahead, not only the nearest
        for v in lane:
            opp[v.vid], passing[v.vid] = None, []
            for w in self.opposing_ahead(v, lane):
                g = self.gap(v, w)
                if w.vid not in v.aware and g >= 0 and self.learns(v, w, g):
                    v.aware[w.vid] = self.t
                    if self._qextra.get(v.vid, 0.0) > 0 and g > self.p.min_warn_m and g > self.vis(v):
                        self.relays.append((self.t, v.vid, w.vid, round(self._qextra[v.vid], 1)))
                    self._meeting(v, w)
                if opp[v.vid] is not None:
                    continue                                # beyond the first blocker: awareness only
                if self.key(v, w) in self.squeeze:
                    passing[v.vid].append(w)
                elif g >= 0:
                    opp[v.vid] = w
                    if not wide:
                        break
        pairs = [(v, opp[v.vid]) for v in lane if opp[v.vid] is not None and v.vid < opp[v.vid].vid
                 and opp.get(opp[v.vid].vid) is v and (v.vid in opp[v.vid].aware or opp[v.vid].vid in v.aware)]
        return dict(lane=lane, lead=lead, opp=opp, passing=passing, pairs=pairs)

    def _act(self, ctx, start=0):
        """Second half of a step: yield decisions (from pair `start` on), motion, contacts, clock.
        Split from _sense so a meeting can be snapshotted just before its decision (ghat/dataset.py)."""
        lane, lead, opp, passing = ctx["lane"], ctx["lead"], ctx["opp"], ctx["passing"]
        if self.p.lookahead and start == 0:
            self._lookahead(lane)
        if self.p.ambulance_priority and start == 0:
            self._ambulance(lane)
        for i in range(start, len(ctx["pairs"])):
            self._before_decide(ctx, i)
            v, o = ctx["pairs"][i]
            self._decide(v, o)
            self._deadlock(v, o)
        for v in lane:
            self._move(v, opp[v.vid], lead[v.vid], passing[v.vid])
        self._contacts()
        self._resume()
        if round(self.t / self.p.dt) % round(self.track_every_s / self.p.dt) == 0:
            self.track += [(self.t, v.vid, v.dir, v.pos) for v in self.vehicles
                           if v.state in ("drive", "to_pullout", "in_pullout")]
        self.t += self.p.dt

    # ---------- look-ahead: stop a deadlock before it happens ----------
    def eta(self, v, x):
        """Free-driving time (s) for v from its position to x, at its speed profile."""
        k = (v.vtype, v.dir)
        if k not in self._cumt:
            self._cumt[k] = np.concatenate([[0.0], np.cumsum(5.0 / np.maximum(self.prof[k], 0.5))])
        c = self._cumt[k]
        i, j = int(self.road.idx(v.pos)), int(self.road.idx(min(max(x, 0.0), self.L)))
        return float(abs(c[j] - c[i]))

    # ---------- ambulance priority ----------
    def _amb_queue(self):
        """An ambulance waiting at an entrance moves to the front of the queue."""
        for d in (1, -1):
            q = self.queues[d]
            for k, a in enumerate(q):
                if a.vtype == "ambulance" and k > 0 and all(w.vtype != "ambulance" for w in q[:k]):
                    q.insert(0, q.pop(k))
                    self.amb_log.append(dict(t=self.t, kind="queue_jump", vid=a.vid, amb=a.vid, v_type="ambulance",
                                             n_ahead=k))

    def _amb_known(self, a, w):
        """Is w told about ambulance a? Radio/sight awareness either way, or both covered by the roadside network."""
        if a.vid in w.aware or w.vid in a.aware:
            return True
        return bool(self.v2v and len(self.rsu) and self._covered(a.pos) and self._covered(w.pos))

    def _ambulance(self, lane):
        """Vehicles near an ambulance make way: those AHEAD of it (same direction) pull into their next free pull-out
        and wait until it has passed; ONCOMING ones pull into a free pull-out before the ambulance reaches them.
        Every instruction is logged with its numbers for the checked explanation (ghat/prevent.py amb_chain)."""
        p = self.p
        for a in [x for x in lane if x.vtype == "ambulance"]:
            for w in sorted(lane, key=lambda x: abs(x.pos - a.pos)):
                if w is a or w.vtype in ("ambulance", "two_wheeler") or w.state != "drive":
                    continue
                same = w.dir == a.dir
                dist = (w.pos - a.pos) * a.dir if same else self.gap(w, a)
                if dist <= 0 or dist > p.amb_notify_m or not (same or self._amb_known(a, w)):
                    continue
                if same and not (a.vid in w.aware or self.v2v or dist <= 300.0):
                    continue                                   # no radio: only a siren heard within ~300 m (ASSUMED)
                stop_need = w.v ** 2 / (2 * p.comfort_decel) + 1.0
                limit = dist - a.length - p.margin_m if not same else math.inf   # oncoming: pull-out must be before the ambulance
                cands = sorted(((self.target_pos(w, po) - w.pos) * w.dir, po["id"], po) for po in self.po
                               if not po["end"] and self.usable(w, po)
                               and stop_need <= (self.target_pos(w, po) - w.pos) * w.dir <= min(limit, stop_need + 300.0))
                po = None
                for dd, _, c in cands:
                    tgt = self.target_pos(w, c)
                    if not any(o.dir != w.dir and o is not w and (o.pos - w.pos) * w.dir > -(o.length + w.length)
                               and (o.pos - tgt) * w.dir <= o.length + p.margin_m for o in lane):
                        po = c                                 # no oncoming vehicle between w and that pull-out
                    break
                if po is None:
                    continue
                w.state, w.target, w.reverse, w.amb_wait = "to_pullout", po, False, a.vid
                po["occ"] = w.vid
                self.amb_log.append(dict(t=self.t, kind="make_way" if same else "oncoming_wait", vid=w.vid, amb=a.vid,
                                         v_type=w.vtype, dist_m=float(dist), po_id=po["id"],
                                         po_km=round(self.target_pos(w, po) / 1000, 2), po_ahead_m=float(cands[0][0])))

    def _covered(self, x):
        return bool(np.any(np.abs(self.rsu - x) <= self.p.rsu_range_m))

    def _lookahead(self, lane):
        """Block-section check (like railway signalling). Before v passes its next free pull-out, look at the one-lane
        stretch after it (up to the following usable pull-out). If a known oncoming vehicle is already in that stretch,
        or will reach its far end before v gets through, one of them must wait: v waits in the pull-out now
        (unless v is an ambulance or reaches the stretch first). Logged for the checked explanation (ghat/prevent.py)."""
        p = self.p
        for v in lane:
            if v.state != "drive" or v.vtype == "two_wheeler":
                continue
            stop_need = v.v ** 2 / (2 * p.comfort_decel) + 1.0
            pos_ahead = sorted(((self.target_pos(v, po) - v.pos) * v.dir, po["id"], po) for po in self.po
                               if not po["end"] and (self.target_pos(v, po) - v.pos) * v.dir > 0)
            first = next(((d, po) for d, _, po in pos_ahead if d >= stop_need and self.usable(v, po)), None)
            if first is None or first[0] > 150.0 + stop_need:
                continue
            d0, po = first
            x_in = self.target_pos(v, po)
            if any(w.dir != v.dir and (w.pos - v.pos) * v.dir > -(v.length + w.length)
                   and (w.pos - x_in) * v.dir <= w.length + p.margin_m for w in lane):
                continue                                       # an oncoming vehicle is already between v and the pull-out
            nxt = next((po2 for d, _, po2 in pos_ahead if d > d0 + 1.0 and self.usable(v, po2)), None)
            x_end = self.target_pos(v, nxt) if nxt is not None else (self.L if v.dir == 1 else 0.0)
            net = p.lookahead_net and len(self.rsu) and self._covered(v.pos)
            for w in lane:
                if w.dir == v.dir or w.state != "drive" or w.vtype == "two_wheeler" or (w.pos - x_in) * v.dir <= 0:
                    continue
                if w.vid not in v.aware and not (net and self._covered(w.pos)):
                    continue
                inside = (w.pos - x_end) * v.dir < 0
                eta_v_end, eta_w_end = self.eta(v, x_end), self.eta(w, x_end)
                if not inside and eta_w_end >= eta_v_end:
                    continue                                   # v is through before w arrives
                eta_v_in = self.eta(v, x_in)
                if not inside:
                    if v.vtype == "ambulance" and w.vtype != "ambulance":
                        continue                               # the ambulance goes first: w waits on its side
                    if eta_v_in < eta_w_end and not (w.vtype == "ambulance" and v.vtype != "ambulance"):
                        continue                               # v reaches the stretch first: w waits on its side
                v.state, v.target, v.reverse = "to_pullout", po, False
                po["occ"] = v.vid
                self.lookahead_log.append(dict(
                    t=self.t, vid=v.vid, kind="pullout", wid=w.vid, po_id=po["id"], x_in=x_in, x_end=x_end, v_pos=v.pos, w_pos=w.pos,
                    end_id=None if nxt is None else nxt["id"], inside=bool(inside), eta_v_in=eta_v_in,
                    eta_v_end=eta_v_end, eta_w_end=eta_w_end, v_type=v.vtype, w_type=w.vtype,
                    how="sight" if self.gap(v, w) <= self.vis(v) else "radio" if w.vid in v.aware else "roadside network"))
                break

    def _before_decide(self, ctx, i):
        """Hook: called before each pair's yield decision. No-op here."""

    def run(self):
        n = int(round(self.p.duration_s / self.p.dt))
        for _ in range(n):
            self.step()
        return self.results()

    def results(self):
        rows = [dict(vid=v.vid, vtype=v.vtype, dir=v.dir, uphill=v.dir == self.up_dir, t_arrive=v.t_arrive,
                     t_enter=v.t_enter, t_exit=v.t_exit, t_divert=v.t_divert, state=v.state,
                     wait_s=(v.t_exit - v.t_arrive) - self.free_s[(v.vtype, v.dir)] if v.state == "done"
                     else (v.t_divert - v.t_arrive) + (self.p.detour_s if math.isnan(v.detour_extra) else v.detour_extra)
                     if v.state == "diverted" else math.nan)
                for v in self.vehicles]
        veh = pd.DataFrame(rows)
        meet = pd.DataFrame([dict(a=k[0], b=k[1], **r) for k, r in self.meetings.items()])
        return veh, meet, summarize(veh, meet, self.mode)


def summarize(veh, meet, mode):
    done = veh[veh.state == "done"] if len(veh) else veh
    div = veh[veh.state == "diverted"] if len(veh) else veh
    waits = pd.concat([done.wait_s, div.wait_s]) if len(veh) else pd.Series(dtype=float)
    m = len(meet)
    return dict(
        mode=mode,
        vehicles_done=int(len(done)),
        meetings=m,
        near_misses=int(meet.near_miss.sum()) if m else 0,
        collisions=int(meet.collision.sum()) if m else 0,
        deadlocks=int(meet.deadlock.sum()) if m else 0,
        diverted=int(len(div)),
        still_waiting=int((veh.state == "queue").sum()) if len(veh) else 0,   # had not entered when time ran out
        mean_wait_s=round(float(waits.mean()), 1) if len(waits) else math.nan,   # diverted: entrance wait + detour_s
        blind_meeting_share=round(float(meet.blind.mean()), 3) if m else math.nan,
    )
