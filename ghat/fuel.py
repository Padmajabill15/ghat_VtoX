"""Fuel use, range and driver notices (optional add-on; read-only: the simulation results never change).

attach(sim, start_pct={vid: %}, pois=df)  -> call before sim.run(); afterwards
    sim.fuel[vid]      fuel bookkeeping per vehicle (start, left, used climbing / descending / idling)
    sim.fuel_notices   list of dict(t, vid, kind, s, text)
       kind "fuel_entry"  before entering: not enough fuel to finish the ghat -> refuel first (+ nearest fuel station)
            "fuel_low"    on the road: about R km left at this slope (+ nearest fuel station)
            "fuel_empty"  the fuel would run out here (the simulator does not stop the vehicle: it is a warning only)
            "poi_start"   before entering: a tourist place near this end of the ghat
            "poi_wait"    while WAITING (stopped >= WAIT_S): a tourist place nearby.
                          Never while moving: notices on a blind hairpin road would distract the driver.
fuel_table(sim, veh) -> one row per vehicle.
Every number here is ASSUMED (typical Indian figures, not measured): change FUEL / UP_K / DOWN_K / DOWN_MIN.
"""
import math

import numpy as np
import pandas as pd

# flat-road economy (km per litre), tank (L), idling (L per hour) -- ASSUMED
FUEL = {
    "car":         dict(kmpl=15.0, tank_l=40.0,  idle_lph=0.8),
    "two_wheeler": dict(kmpl=45.0, tank_l=10.0,  idle_lph=0.2),
    "truck":       dict(kmpl=4.0,  tank_l=300.0, idle_lph=2.5),
    "bus":         dict(kmpl=4.5,  tank_l=200.0, idle_lph=2.0),
    "ambulance":   dict(kmpl=10.0, tank_l=60.0,  idle_lph=1.0),
}
UP_K, DOWN_K, DOWN_MIN = 0.08, 0.06, 0.3     # +8% fuel per % climb; -6% per % descent, never below 30% of flat use
MAX_GRADE, SMOOTH_M = 15.0, 200.0            # slope from elevation smoothed over 200 m, capped at +-15 %
RESERVE = 1.15                               # ask for 15% more fuel than the climb needs
LOW_KM, WAIT_S, POI_NEAR_M = 20.0, 120.0, 1500.0


def L(x):
    """Litres for text: two decimals below 10 L."""
    return f"{x:.2f}" if abs(x) < 10 else f"{x:.1f}"


def litres_per_km(vtype, grade_pct):
    """Fuel per km for a vehicle type on a slope (positive = climbing in the direction of travel)."""
    f = 1 + UP_K * grade_pct if grade_pct >= 0 else max(DOWN_MIN, 1 + DOWN_K * grade_pct)
    return f / FUEL[vtype]["kmpl"]


def road_grade(road):
    """Slope (%) per road sample, from elevation smoothed over SMOOTH_M and capped at +-MAX_GRADE."""
    s = np.asarray(road.s, float)
    z = road.df["z_m"].to_numpy(float) if "z_m" in road.df else np.zeros(len(s))
    if len(s) < 3:
        return np.zeros(len(s))
    ds = float(np.median(np.diff(s)))
    w = max(1, int(SMOOTH_M / ds))
    zs = np.convolve(np.pad(z, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    return np.clip(np.gradient(zs, s) * 100, -MAX_GRADE, MAX_GRADE)


class FuelModel:
    """Per-type cumulative fuel along the road, so 'fuel needed to the end' and 'range' are quick."""

    def __init__(self, road):
        self.road, self.s, self.L = road, np.asarray(road.s, float), float(road.length)
        self.g = road_grade(road)
        seg = np.diff(self.s, append=self.s[-1]) / 1000.0                 # km of each sample
        self.cum = {}
        for t in FUEL:
            up = np.array([litres_per_km(t, g) for g in self.g]) * seg      # fuel of each sample going +s
            dn = np.array([litres_per_km(t, -g) for g in self.g]) * seg     # ... going -s
            self.cum[t] = (np.concatenate([[0], np.cumsum(up)]), np.concatenate([[0], np.cumsum(dn)]))

    def _i(self, pos):
        return int(self.road.idx(min(max(pos, 0.0), self.L)))

    def need_to_end(self, vtype, d, pos):
        """Litres to drive from pos to the end of the ghat in direction d (+1 / -1)."""
        cu, cd = self.cum[vtype]
        i = self._i(pos)
        return float(cu[-1] - cu[i]) if d == 1 else float(cd[i])

    def range_km(self, vtype, d, pos, litres):
        """How far (km) the fuel lasts going in direction d from pos: the rest of the ghat at its real slope,
        then flat road beyond it."""
        if litres <= 0:
            return 0.0
        need = self.need_to_end(vtype, d, pos)
        rest = (self.L - pos if d == 1 else pos) / 1000.0
        if litres >= need:
            return rest + (litres - need) * FUEL[vtype]["kmpl"]
        cu, cd = self.cum[vtype]
        i = self._i(pos)
        if d == 1:
            j = int(np.searchsorted(cu, cu[i] + litres))
            return max(0.0, (self.s[min(j, len(self.s) - 1)] - pos) / 1000.0)
        target = cd[i] - litres
        j = int(np.searchsorted(cd, target))
        return max(0.0, (pos - self.s[min(j, len(self.s) - 1)]) / 1000.0)

    def grade_at(self, pos, motion):
        return float(self.g[self._i(pos)]) * (1 if motion >= 0 else -1)


def nearest(pois, pos, kind=None, category=None, d=None):
    """Nearest POI to road position pos (m). Returns (row, along_m, signed: + ahead / - behind for direction d)."""
    if pois is None or not len(pois):
        return None, None, None
    p = pois
    if kind:
        p = p[p.kind == kind]
    if category:
        p = p[p.category == category]
    if not len(p):
        return None, None, None
    along = (p.s_m - pos).abs() + p.dist_road_m
    r = p.loc[along.idxmin()]
    signed = (r.s_m - pos) * (d or 1)
    return r, float(along.min()), float(signed)


def _station_text(pois, pos, d):
    r, along, signed = nearest(pois, pos, category="fuel", d=d)
    if r is None:
        return " (no fuel station data: fetch nearby places)"
    where = "ahead" if signed >= 0 else "behind"
    return f" Nearest fuel station: {r['name']}, about {along / 1000:.1f} km {where}."


def attach(sim, start_pct=None, pois=None, seed=11, low_km=LOW_KM, low_share=0.2):
    """Track fuel for every vehicle from the moment it arrives. start_pct = {vid: % of tank}; vehicles not in it get a
    random level (low_share of them low, 1-8 %, the rest 30-100 %) from a separate random stream."""
    model = FuelModel(sim.road)
    rng = np.random.default_rng(seed)
    sim.fuel, sim.fuel_notices, sim.fuel_model = {}, [], model
    start_pct = dict(start_pct or {})
    orig = sim.step
    stopped = {}

    def note(v, kind, text):
        sim.fuel_notices.append(dict(t=round(sim.t, 1), vid=v.vid, kind=kind, s=round(float(v.pos), 1), text=text))

    def step():
        dt = sim.p.dt
        orig()
        for v in sim.vehicles:
            if v.state == "done":
                continue
            f = sim.fuel.get(v.vid)
            if f is None:
                pct = start_pct.get(v.vid)
                if pct is None or (isinstance(pct, float) and math.isnan(pct)):
                    pct = rng.uniform(1, 8) if rng.random() < low_share else rng.uniform(30, 100)
                tank = FUEL[v.vtype]["tank_l"]
                f = sim.fuel[v.vid] = dict(vtype=v.vtype, dir=v.dir, start_pct=round(float(pct), 1),
                                           start_l=tank * float(pct) / 100, left_l=tank * float(pct) / 100,
                                           up_l=0.0, down_l=0.0, idle_l=0.0, km=0.0, last=float(v.pos), flags=set())
                need = model.need_to_end(v.vtype, v.dir, v.pos) * RESERVE
                if f["left_l"] < need:
                    note(v, "fuel_entry", f"REFUEL BEFORE ENTERING: the {model.L / 1000:.1f} km ghat needs about {L(need)} L "
                                          f"for this {v.vtype.replace('_', '-')}, you have {L(f['left_l'])} L."
                                          + _station_text(pois, v.pos, v.dir))
                    f["flags"].add("entry")
                if pois is not None and len(pois):
                    r, along, _ = nearest(pois, v.pos, category="tourist")
                    if r is not None and along <= POI_NEAR_M * 2:
                        note(v, "poi_start", f"Before you start: {r['name']} ({r['kind']}) is {along / 1000:.1f} km from the "
                                       f"{'bottom' if v.dir == sim.up_dir else 'top'} of the ghat.")
                continue
            if v.state == "diverted":
                continue
            moved = abs(float(v.pos) - f["last"])
            if moved > 1e-6:
                motion = 1 if v.pos > f["last"] else -1
                g = model.grade_at((v.pos + f["last"]) / 2, motion)
                use = litres_per_km(v.vtype, g) * moved / 1000
                f["up_l" if g > 0 else "down_l"] += use
                f["km"] += moved / 1000
                stopped.pop(v.vid, None)
            else:
                use = FUEL[v.vtype]["idle_lph"] * dt / 3600
                f["idle_l"] += use
                stopped.setdefault(v.vid, sim.t)
            f["left_l"] -= use
            f["last"] = float(v.pos)
            if v.state == "queue":
                continue
            rng_km = model.range_km(v.vtype, v.dir, v.pos, f["left_l"])
            if f["left_l"] <= 0 and "empty" not in f["flags"]:
                f["flags"].add("empty")
                note(v, "fuel_empty", f"OUT OF FUEL at km {v.pos / 1000:.2f}: this vehicle would stop here and block the lane.")
            elif rng_km < low_km and "low" not in f["flags"] and f["left_l"] > 0:
                f["flags"].add("low")
                note(v, "fuel_low", f"LOW FUEL: about {rng_km:.0f} km left at this slope ({L(f['left_l'])} L)."
                                    + _station_text(pois, v.pos, v.dir))
            t0 = stopped.get(v.vid)
            if (pois is not None and len(pois) and t0 is not None and sim.t - t0 >= WAIT_S
                    and "poi_wait" not in f["flags"]):
                r, along, signed = nearest(pois, v.pos, category="tourist", d=v.dir)
                if r is not None and along <= POI_NEAR_M:
                    f["flags"].add("poi_wait")
                    note(v, "poi_wait", f"While you wait ({(sim.t - t0) / 60:.0f} min so far): {r['name']} ({r['kind']}) is "
                                   f"about {along / 1000:.1f} km {'ahead' if signed >= 0 else 'behind'}.")
    sim.step = step
    return sim


def fuel_table(sim, veh):
    """One row per vehicle: start, used (climbing / descending / idling), left, ghat km/l, range left."""
    rows = []
    vt = dict(zip(veh.vid, veh.state)) if len(veh) else {}
    for vid, f in getattr(sim, "fuel", {}).items():
        used = f["up_l"] + f["down_l"] + f["idle_l"]
        v = next(w for w in sim.vehicles if w.vid == vid)
        rng_km = sim.fuel_model.range_km(f["vtype"], f["dir"], v.pos, f["left_l"]) if v.state not in ("done", "diverted") \
            else f["left_l"] * FUEL[f["vtype"]]["kmpl"]
        rows.append(dict(vehicle=f"{f['vtype']} #{vid}", state=vt.get(vid, v.state), start_pct=f["start_pct"],
                         start_l=round(f["start_l"], 2), used_l=round(used, 2), climbing_l=round(f["up_l"], 2),
                         descending_l=round(f["down_l"], 2), idling_l=round(f["idle_l"], 2), left_l=round(f["left_l"], 2),
                         km_on_ghat=round(f["km"], 2), ghat_kmpl=round(f["km"] / (f["up_l"] + f["down_l"]), 1) if f["up_l"] + f["down_l"] > 0 else np.nan,
                         range_left_km=round(max(rng_km, 0.0), 1), warnings=", ".join(sorted(x for x in f["flags"] if x != "poi_wait")) or "-"))
    return pd.DataFrame(rows)
