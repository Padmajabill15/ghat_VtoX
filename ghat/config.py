"""Settings for the blind-spot detector.

Every number here is an ASSUMPTION you can change from the command line.
The sight-distance values (reaction time, friction) are common textbook
defaults and must be checked against the IRC hill-road tables
(IRC:52-2019 / IRC:SP:48) before you quote them in a report.
"""
from dataclasses import dataclass, asdict


@dataclass
class DetectionParams:
    # --- sampling and smoothing -------------------------------------------
    spacing_m: float = 5.0            # centreline is resampled to this spacing
    xy_smooth_sigma_m: float = 6.0    # light smoothing of the OSM centreline
    z_smooth_sigma_m: float = 25.0    # elevation smoothing (SRTM is only ~90 m resolution)
    curvature_half_window: int = 2    # curvature uses points +-N samples away (=10 m at 5 m spacing)

    # --- driver / vehicle model --------------------------------------------
    design_speed_kmh: float = 30.0    # typical ghat design speed is 20-40 km/h
    reaction_time_s: float = 2.5
    friction: float = 0.38
    eye_height_m: float = 1.2
    object_height_m: float = 1.2      # an oncoming vehicle is seen by its roof

    # --- obstruction model -------------------------------------------------
    # Distance from the road centreline to the hillside / vegetation on the
    # INSIDE of a bend. Unknown without a terrain survey, so it is a knob;
    # the detector prints a sensitivity table for several values.
    setback_m: float = 3.0
    max_range_m: float = 250.0        # look-ahead limit
    use_vertical: bool = True         # also check crests using elevation

    # --- hairpin definition ------------------------------------------------
    hairpin_max_radius_m: float = 45.0
    hairpin_min_turn_deg: float = 120.0

    def as_dict(self):
        return asdict(self)
