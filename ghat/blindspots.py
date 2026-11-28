"""Blind-spot detection along a single-lane ghat road.

Idea
----
A driver at point i looks forward along the road. We ask: how far ahead can
the driver see an oncoming vehicle before the view is blocked?

* Horizontal block: on the inside of every bend there is a hillside or
  vegetation `setback_m` metres from the road centreline. The straight sight
  line (chord) to a point ahead cuts across the inside of the bend. If the
  chord goes deeper than `setback_m`, the view is blocked.
      (small-angle check: S ~ sqrt(8 * R * setback))
* Vertical block: at a crest the road surface rises above the sight line
  from the driver's eye to the top of the oncoming vehicle.

Available sight distance (ASD) is the distance to the FIRST blocking point.

Required distance: two vehicles meet head-on on one lane, so each must be
able to stop. Required = stopping distance going uphill + stopping distance
going downhill (this equals 2 x SSD on flat ground, the usual "intermediate
sight distance" idea). A point is a BLIND SPOT when ASD < required.
"""
import numpy as np
import pandas as pd


def stopping_distance(v_kmh, grade_pct, reaction_time_s, friction):
    """SSD = 0.278 V t + V^2 / (254 (f + G)),  V in km/h, G as a fraction (+ uphill)."""
    g = grade_pct / 100.0
    brake = np.maximum(friction + g, 0.05)  # guard against near-zero / negative braking
    return 0.278 * v_kmh * reaction_time_s + (v_kmh ** 2) / (254.0 * brake)


def required_meeting_distance(grade_pct, p):
    g = np.nan_to_num(np.abs(np.asarray(grade_pct, float)), nan=0.0)
    return (stopping_distance(p.design_speed_kmh, g, p.reaction_time_s, p.friction)
            + stopping_distance(p.design_speed_kmh, -g, p.reaction_time_s, p.friction))


def _asd_one_direction(x, y, z, kappa, s, p):
    """Look-ahead sight distance in the direction of increasing index."""
    n = len(x)
    sp = p.spacing_m
    K = int(p.max_range_m / sp)
    # which side the hillside is on: +1 left bend, -1 right bend, 0 nearly straight
    side = np.where(np.abs(kappa) > 1.0 / 2000.0, np.sign(kappa), 0.0)
    have_z = bool(np.all(np.isfinite(z)))
    he, ho, m = p.eye_height_m, p.object_height_m, p.setback_m

    asd_h = np.full(n, p.max_range_m)
    asd_v = np.full(n, p.max_range_m)

    def _crossing(prev_val, val, limit, k):
        # The view is clear at sample k-1 and blocked at sample k. Find where in between
        # it becomes blocked by linear interpolation, instead of rounding up to sample k
        # (rounding up created the artificial "20 m floor" on tight hairpins).
        frac = (limit - prev_val) / (val - prev_val) if val > prev_val else 1.0
        return (s[i + k - 1] - s[i]) + float(np.clip(frac, 0.0, 1.0)) * (s[i + k] - s[i + k - 1])

    for i in range(n):
        kmax = min(K, n - 1 - i)
        found_h = False
        found_v = not (have_z and p.use_vertical)
        # Over one sample step the sight line runs along the road itself:
        # it cuts 0 m into the bend, and passes min(he, ho) above the road surface.
        prev_dev, prev_exc = 0.0, -min(he, ho)
        for k in range(2, kmax + 1):
            j = slice(i + 1, i + k)  # intermediate points
            if not found_h:
                ux, uy = x[i + k] - x[i], y[i + k] - y[i]
                norm = np.hypot(ux, uy)
                if norm > 0:
                    ux, uy = ux / norm, uy / norm
                    vx, vy = x[j] - x[i], y[j] - y[i]
                    cross = ux * vy - uy * vx  # >0: point is left of chord
                    # chord lies on the inside of a bend when sign(kappa) * (-cross) > 0
                    dev = float((side[j] * (-cross)).max())
                    if dev > m:
                        asd_h[i] = _crossing(prev_dev, dev, m, k)
                        found_h = True
                    prev_dev = dev
            if not found_v:
                frac = (s[j] - s[i]) / (s[i + k] - s[i])
                sight = (z[i] + he) + ((z[i + k] + ho) - (z[i] + he)) * frac
                exc = float((z[j] - sight).max())  # >0: road surface rises above the sight line
                if exc > 0:
                    asd_v[i] = _crossing(prev_exc, exc, 0.0, k)
                    found_v = True
                prev_exc = exc
            if found_h and found_v:
                break
    return asd_h, asd_v


def available_sight(df, p):
    """ASD in both travel directions. 'fwd' = increasing s, 'bwd' = decreasing s."""
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    z = df["z_m"].to_numpy()
    kappa = df["curvature_1pm"].to_numpy()
    s = df["s_m"].to_numpy()

    fh, fv = _asd_one_direction(x, y, z, kappa, s, p)

    # reverse the road: positions flip, left bends become right bends
    s_rev = s[-1] - s[::-1]
    bh, bv = _asd_one_direction(x[::-1], y[::-1], z[::-1], -kappa[::-1], s_rev, p)
    bh, bv = bh[::-1], bv[::-1]

    out = df.copy()
    out["asd_fwd_h_m"], out["asd_fwd_v_m"] = fh, fv
    out["asd_bwd_h_m"], out["asd_bwd_v_m"] = bh, bv
    out["asd_fwd_m"] = np.minimum(fh, fv)
    out["asd_bwd_m"] = np.minimum(bh, bv)
    out["required_m"] = required_meeting_distance(out["gradient_pct"], p)
    out["blind_fwd"] = out["asd_fwd_m"] < out["required_m"]
    out["blind_bwd"] = out["asd_bwd_m"] < out["required_m"]
    out["blind"] = out["blind_fwd"] | out["blind_bwd"]
    return out


def blind_stretches(df, hairpins, p, merge_gap_samples=3):
    """Merge consecutive blind samples into stretches and describe each one."""
    flag = df["blind"].to_numpy()
    runs, start = [], None
    for i, f in enumerate(flag):
        if f and start is None:
            start = i
        if (not f) and start is not None:
            runs.append([start, i - 1])
            start = None
    if start is not None:
        runs.append([start, len(flag) - 1])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap_samples:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    rows = []
    for a, b in merged:
        seg = df.iloc[a:b + 1]
        h_def = (seg["required_m"] - np.minimum(seg["asd_fwd_h_m"], seg["asd_bwd_h_m"])).clip(lower=0).sum()
        v_def = (seg["required_m"] - np.minimum(seg["asd_fwd_v_m"], seg["asd_bwd_v_m"])).clip(lower=0).sum()
        cause = "horizontal (bend)" if h_def >= v_def else "vertical (crest)"
        if h_def > 0 and v_def > 0 and min(h_def, v_def) > 0.5 * max(h_def, v_def):
            cause = "both"
        near = ""
        if len(hairpins):
            lo, hi = seg["s_m"].iloc[0] - 30, seg["s_m"].iloc[-1] + 30
            hit = hairpins[(hairpins["s_end_m"] >= lo) & (hairpins["s_start_m"] <= hi)]
            near = ",".join(str(int(h)) for h in hit["hairpin_id"])
        both_dirs = seg["blind_fwd"].any() and seg["blind_bwd"].any()
        dirs = "both" if both_dirs else ("increasing s" if seg["blind_fwd"].any() else "decreasing s")
        rows.append({
            "stretch_id": len(rows) + 1,
            "s_start_m": seg["s_m"].iloc[0], "s_end_m": seg["s_m"].iloc[-1],
            "length_m": seg["s_m"].iloc[-1] - seg["s_m"].iloc[0] + p.spacing_m,
            "min_asd_m": float(np.minimum(seg["asd_fwd_m"], seg["asd_bwd_m"]).min()),
            "required_m": float(seg["required_m"].max()),
            "cause": cause, "affected_direction": dirs, "near_hairpin": near,
            "lat_start": seg["lat"].iloc[0], "lon_start": seg["lon"].iloc[0],
            "lat_end": seg["lat"].iloc[-1], "lon_end": seg["lon"].iloc[-1],
        })
    return pd.DataFrame(rows)


def sensitivity(df_geom, hairpins, p, setbacks=(2.0, 3.0, 5.0, 8.0), s_max=None):
    """How much of the road counts as blind for different assumed hillside distances.

    s_max: only count the road up to this distance (m). Sight is still computed on
    the whole road, so the view past s_max is the real road, not an empty end.
    """
    from dataclasses import replace
    keep = df_geom["s_m"] <= s_max if s_max is not None else slice(None)
    total = df_geom.loc[keep, "s_m"].iloc[-1] + p.spacing_m
    rows = []
    for m in setbacks:
        pm = replace(p, setback_m=float(m))
        res = available_sight(df_geom, pm).loc[keep].reset_index(drop=True)
        blind_len = res["blind"].sum() * p.spacing_m
        rows.append({"setback_m": m, "blind_length_m": blind_len,
                     "blind_share_pct": 100.0 * blind_len / total,
                     "stretches": len(blind_stretches(res, hairpins, pm))})
    return pd.DataFrame(rows)
