"""Current weather for a road (free Open-Meteo API, no key) and an ASSUMED mapping to simulator settings.
Needs internet for fetch_weather(); weather_to_params() is a plain function and needs none.
ASSUMPTIONS (not measured): wet-road friction 0.30 for rain, 0.25 for heavy rain; sight limited to the visibility
reported (fog/mist). Dry = the project default 0.38. Textbook wet-road values vary a lot; check before quoting."""
import requests

URL = "https://api.open-meteo.com/v1/forecast"
DRY_FRICTION, WET_FRICTION, HEAVY_FRICTION = 0.38, 0.30, 0.25
RAIN_MM, HEAVY_MM = 0.1, 2.5          # mm in the last hour: rain / heavy rain
MAX_SIGHT_M = 250.0                   # the blind-spot model's look-ahead limit


def fetch_weather(lat, lon, get=None, timeout=15):
    """-> dict(precip_mm, visibility_m or None, time). Raises RuntimeError with a plain message on failure."""
    get = get or requests.get
    try:
        r = get(URL, params={"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
                             "current": "precipitation,rain", "hourly": "visibility", "forecast_hours": 1,
                             "timezone": "auto"}, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        cur = j.get("current") or {}
        vis = (j.get("hourly") or {}).get("visibility") or []
        return {"precip_mm": float(cur.get("precipitation", cur.get("rain", 0.0)) or 0.0),
                "visibility_m": float(vis[0]) if vis and vis[0] is not None else None,
                "time": cur.get("time", "")}
    except Exception as e:  # no internet, server error, odd answer
        raise RuntimeError(f"Weather service did not answer ({str(e)[:100]}). Using dry-weather defaults.")


def weather_to_params(w):
    """Weather dict -> (friction, vis_cap_m or None, text). Pure function."""
    if not w:
        return DRY_FRICTION, None, "No weather data: dry defaults."
    mm = float(w.get("precip_mm") or 0.0)
    fr = HEAVY_FRICTION if mm >= HEAVY_MM else WET_FRICTION if mm >= RAIN_MM else DRY_FRICTION
    vis = w.get("visibility_m")
    cap = float(vis) if vis is not None and float(vis) < MAX_SIGHT_M else None
    state = "heavy rain" if mm >= HEAVY_MM else "rain" if mm >= RAIN_MM else "dry"
    txt = f"{state} ({mm:.1f} mm/h), friction {fr:.2f}" + (f", sight limited to {cap:.0f} m" if cap else ", no fog limit")
    return fr, cap, txt
