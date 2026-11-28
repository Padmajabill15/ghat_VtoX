"""Load a detected road (segments.csv) for the simulator."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLS = ["s_m", "curvature_1pm", "gradient_pct", "asd_fwd_m", "asd_bwd_m", "required_m", "blind"]


def road_dir_for_speed(speed_kmh, outputs="outputs", prefix="devimane_to7.3km_v"):
    """--speed 30 -> outputs/devimane_to7.3km_v30 (must exist)."""
    d = Path(outputs) / f"{prefix}{int(speed_kmh)}"
    if not (d / "segments.csv").exists():
        raise FileNotFoundError(f"{d / 'segments.csv'} not found")
    return d


@dataclass
class SimRoad:
    s: np.ndarray            # station along road (m), increasing
    curvature: np.ndarray    # 1/m (abs)
    gradient: np.ndarray     # % in +s direction (positive = uphill going forward)
    vis_fwd: np.ndarray      # visible distance looking in +s (m)
    vis_bwd: np.ndarray      # visible distance looking in -s (m)
    required: np.ndarray     # required meeting sight distance (m)
    blind: np.ndarray        # bool
    df: pd.DataFrame

    @property
    def length(self):
        return float(self.s[-1])

    def idx(self, pos):
        """Index of the 5 m segment containing position(s) pos."""
        return np.clip(np.searchsorted(self.s, pos, side="right") - 1, 0, len(self.s) - 1)


def load_road(path, to_km=None, verbose=True):
    """path: road folder or its segments.csv (required). to_km: cut road at this length."""
    p = Path(path)
    if p.is_dir():
        p = p / "segments.csv"
    if verbose:
        print(f"road loaded: {p.resolve()}")
    df = pd.read_csv(p)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{p} missing columns {missing}")
    df = df.sort_values("s_m").reset_index(drop=True)
    if to_km is not None:
        df = df[df.s_m <= to_km * 1000].reset_index(drop=True)
    return SimRoad(
        s=df.s_m.to_numpy(float),
        curvature=np.abs(df.curvature_1pm.to_numpy(float)),
        gradient=df.gradient_pct.to_numpy(float),
        vis_fwd=df.asd_fwd_m.to_numpy(float),
        vis_bwd=df.asd_bwd_m.to_numpy(float),
        required=df.required_m.to_numpy(float),
        blind=df.blind.astype(bool).to_numpy(),
        df=df,
    )
