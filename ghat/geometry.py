"""Road centreline geometry: projection, resampling, heading, curvature, gradient, hairpins."""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def to_xy(lon, lat, epsg=None):
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    if epsg is None:
        epsg = utm_epsg(float(np.mean(lon)), float(np.mean(lat)))
    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = tf.transform(lon, lat)
    return np.asarray(x), np.asarray(y), epsg


def to_lonlat(x, y, epsg):
    tf = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = tf.transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(lon), np.asarray(lat)


def cumulative_s(x, y):
    ds = np.hypot(np.diff(x), np.diff(y))
    return np.r_[0.0, np.cumsum(ds)]


def _interp_finite(s_new, s, v):
    """Linear interpolation that ignores NaNs; all-NaN stays NaN."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return np.full(len(s_new), np.nan)
    if ok.sum() == 1:
        return np.full(len(s_new), v[ok][0])
    return np.interp(s_new, s[ok], v[ok])


def resample(x, y, z, spacing):
    """Resample a polyline to equal spacing along its length."""
    s = cumulative_s(x, y)
    keep = np.r_[True, np.diff(s) > 1e-6]  # drop duplicate points
    x, y, s = x[keep], y[keep], s[keep]
    z = np.asarray(z, float)[keep] if z is not None else np.full(len(x), np.nan)
    s_new = np.arange(0.0, s[-1] + 1e-9, spacing)
    return (s_new,
            np.interp(s_new, s, x),
            np.interp(s_new, s, y),
            _interp_finite(s_new, s, z))


def _smooth(v, sigma_m, spacing):
    sigma = sigma_m / spacing
    if sigma <= 0 or not np.all(np.isfinite(v)):
        return v
    return gaussian_filter1d(v, sigma, mode="nearest")


def compute_geometry(lon, lat, elev, params):
    """Return a per-sample table: s, x, y, lon, lat, z, heading, curvature, radius, gradient."""
    x, y, epsg = to_xy(lon, lat)
    s, x, y, z = resample(x, y, elev, params.spacing_m)
    sp = params.spacing_m

    xs = _smooth(x, params.xy_smooth_sigma_m, sp)
    ys = _smooth(y, params.xy_smooth_sigma_m, sp)
    zs = _smooth(z, params.z_smooth_sigma_m, sp) if np.any(np.isfinite(z)) else z

    dx = np.gradient(xs, s)
    dy = np.gradient(ys, s)
    theta = np.unwrap(np.arctan2(dy, dx))  # radians, counter-clockwise positive

    n = len(s)
    idx = np.arange(n)
    h = params.curvature_half_window
    lo = np.clip(idx - h, 0, n - 1)
    hi = np.clip(idx + h, 0, n - 1)
    den = s[hi] - s[lo]
    kappa = np.where(den > 0, (theta[hi] - theta[lo]) / np.where(den > 0, den, 1), 0.0)

    radius = np.where(np.abs(kappa) > 1e-4, 1.0 / np.maximum(np.abs(kappa), 1e-12), 1e4)
    grad = np.gradient(zs, s) * 100.0 if np.all(np.isfinite(zs)) else np.full(n, np.nan)
    lon_s, lat_s = to_lonlat(xs, ys, epsg)

    df = pd.DataFrame({
        "s_m": s, "x": xs, "y": ys, "lon": lon_s, "lat": lat_s, "z_m": zs,
        "heading_deg": np.degrees(theta), "curvature_1pm": kappa,
        "radius_m": radius, "gradient_pct": grad,
    })
    df.attrs["epsg"] = int(epsg)
    return df


def find_hairpins(df, params):
    """Group tight curves into hairpins: runs of small radius with a large total turn."""
    k = np.abs(df["curvature_1pm"].to_numpy())
    tight = k > (1.0 / params.hairpin_max_radius_m)
    theta = np.radians(df["heading_deg"].to_numpy())
    s = df["s_m"].to_numpy()

    runs, start = [], None
    for i, t in enumerate(tight):
        if t and start is None:
            start = i
        if (not t) and start is not None:
            runs.append([start, i - 1])
            start = None
    if start is not None:
        runs.append([start, len(tight) - 1])

    # merge runs separated by a short gap (noise inside one bend)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 3:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    rows = []
    for a, b in merged:
        # The curvature estimate is blurred by its window, so the threshold crosses a few
        # metres inside each end of the arc. Measure the turn over the run widened by that
        # window so the angle is not under-counted.
        e = params.curvature_half_window
        a_e, b_e = max(a - e, 0), min(b + e, len(theta) - 1)
        turn = abs(np.degrees(theta[b_e] - theta[a_e]))
        if turn >= params.hairpin_min_turn_deg:
            mid = (a + b) // 2
            rows.append({
                "hairpin_id": len(rows) + 1,
                "s_start_m": s[a], "s_end_m": s[b],
                "turn_deg": turn,
                "min_radius_m": float(df["radius_m"].iloc[a:b + 1].min()),
                "lon": df["lon"].iloc[mid], "lat": df["lat"].iloc[mid],
            })
    return pd.DataFrame(rows, columns=["hairpin_id", "s_start_m", "s_end_m", "turn_deg",
                                       "min_radius_m", "lon", "lat"])
