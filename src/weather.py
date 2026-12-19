"""Weather rule + advice. Combines the photo result with the next 72 hours of Open-Meteo forecast.

    get_advice(photo_result, lat, lon) -> dict          # the one function the backend needs
    python -m src.weather Etawah                        # live forecast summary for one location

photo_result is "EB", "Healthy", "LB", "Other", or the dict returned by predict.predict_image (its
"answer" may be "not sure", then top_class and second_class are used).
"""
import datetime as dt
import math
import sys

import requests

# ---------------- the approved rule: every number lives here ----------------
API_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_FIELDS = ("temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m")
TIMEOUT_S = 10
FORECAST_DAYS = 4                 # from today 00:00, so 72 h after the current hour are always covered
TIMEZONE = "Asia/Kolkata"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))  # India has no daylight saving
HORIZON_H = 72
BLOCK_H = 24                      # three blocks: day 1, 2, 3, counted from the current hour

BLIGHT_TEMP_MIN_C = 7.2
BLIGHT_TEMP_MAX_C = 26.6
HUMID_RH = 90                     # relative humidity (%) that counts as "humid", for both diseases
BLIGHT_DAY_MIN_HOURS = 6          # blight hours in a block that make it a late-blight day

WET_DAY_MIN_HUMID_HOURS = 6
WET_DAY_MIN_RAIN_MM = 1.0
EB_RAISED_MIN_WET_DAYS = 2

SPRAY_LOOKAHEAD_H = 24
SPRAY_FIRST_HOUR = 6              # 6 AM
SPRAY_LAST_HOUR = 18              # 6 PM (spraying must END by then)
SPRAY_MAX_WIND_KMH = 15
SPRAY_DRY_BELOW_MM = 0.1          # "no rain" = less than this
SPRAY_DRY_HOURS_AFTER = 4         # the hour itself and this many following hours must be dry
# Open-Meteo's precipitation stamped T fell during the hour BEFORE T, so hour [H, H+1) is stamped H+1
RAIN_STAMP_OFFSET_H = 1
# -----------------------------------------------------------------------------

# Approximate city-centre coordinates (latitude, longitude)
LOCATIONS = {
    "Mainpuri": (27.23, 79.02),
    "Etawah": (26.78, 79.02),
    "Jaswantnagar": (26.88, 78.90),
    "Agra": (27.18, 78.01),
    "Kanpur": (26.45, 80.33),
    "Lucknow": (26.85, 80.95),
    "Varanasi": (25.32, 82.97),
}

DISCLAIMER = "Follow the product label and ask your local agriculture officer what to spray."
MSG_NO_WINDOW = "No good spraying window in the next 24 hours, check again later"
MSG_OTHER = "This does not look like a potato leaf. Please take a clear photo of a single potato leaf."
MSG_NO_WEATHER = "Weather unavailable, advice is based on the photo only."
SPRAY_ADVICE = ("Spray now", "Spray soon")

ADVICE_LB = {"High": "Spray now", "Medium": "Spray soon", "Low": "Spray soon"}       # by late blight risk
ADVICE_EB = {"Raised": "Spray soon", "Normal": "Monitor"}                            # by early blight risk
ADVICE_HEALTHY = {"High": "Monitor closely", "Medium": "Monitor", "Low": "No action"}  # by late blight risk
ADVICE_NO_WEATHER = {"LB": "Spray soon", "EB": "Monitor", "Healthy": "No action"}

NAMES = {"EB": "early blight", "LB": "late blight", "Healthy": "a healthy leaf", "Other": "not a potato leaf"}


class WeatherUnavailable(Exception):
    """The forecast could not be fetched or makes no sense."""


def now_ist() -> dt.datetime:
    """Current time in India, without timezone info (like the times Open-Meteo returns)."""
    return dt.datetime.now(IST).replace(tzinfo=None)


def fetch_forecast(lat: float, lon: float) -> dict:
    """Hourly lists {"time": [...], "temperature_2m": [...], ...} starting at the CURRENT hour."""
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(HOURLY_FIELDS), "wind_speed_unit": "kmh",
              "timezone": TIMEZONE, "forecast_days": FORECAST_DAYS}
    try:
        reply = requests.get(API_URL, params=params, timeout=TIMEOUT_S)
        reply.raise_for_status()
        hourly = reply.json()["hourly"]
        times = [dt.datetime.fromisoformat(t) for t in hourly["time"]]
        start = times.index(now_ist().replace(minute=0, second=0, microsecond=0))
        out = {"time": hourly["time"][start:]}
        for field in HOURLY_FIELDS:
            values = hourly[field]
            if len(values) != len(times):
                raise ValueError(f"{field}: {len(values)} values for {len(times)} times")
            out[field] = values[start:]
            # missing values (null) in the hours we will use make the answer unreliable
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in out[field][:HORIZON_H]):
                raise ValueError(f"{field}: missing or non-numeric values")
        if len(out["time"]) < HORIZON_H:
            raise ValueError(f"only {len(out['time'])} hours of forecast")
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        raise WeatherUnavailable(f"{type(e).__name__}: {e}") from e
    return out


def compute_risks(hourly: dict) -> dict:
    """hourly must start at the current hour. Uses the first 72 hours, as three 24-hour blocks."""
    if len(hourly["time"]) < HORIZON_H:
        raise ValueError(f"need {HORIZON_H} hours, got {len(hourly['time'])}")
    days = []
    for d in range(HORIZON_H // BLOCK_H):
        part = slice(d * BLOCK_H, (d + 1) * BLOCK_H)
        temp, rh = hourly["temperature_2m"][part], hourly["relative_humidity_2m"][part]
        rain = round(sum(hourly["precipitation"][part]), 2)  # rounded: ten times 0.1 must count as 1.0
        blight_hours = sum(BLIGHT_TEMP_MIN_C <= t <= BLIGHT_TEMP_MAX_C and h >= HUMID_RH for t, h in zip(temp, rh))
        humid_hours = sum(h >= HUMID_RH for h in rh)
        days.append({"day": d + 1, "start": hourly["time"][part.start], "t_min": min(temp), "t_max": max(temp),
                     "blight_hours": blight_hours, "humid_hours": humid_hours, "rain_mm": rain,
                     "blight_day": blight_hours >= BLIGHT_DAY_MIN_HOURS,
                     "wet_day": humid_hours >= WET_DAY_MIN_HUMID_HOURS or rain >= WET_DAY_MIN_RAIN_MM})
    blight = [d["blight_day"] for d in days]
    if any(a and b for a, b in zip(blight, blight[1:])):
        late = "High"
    else:
        late = "Medium" if any(blight) else "Low"
    early = "Raised" if sum(d["wet_day"] for d in days) >= EB_RAISED_MIN_WET_DAYS else "Normal"
    return {"late_blight": late, "early_blight": early, "days": days}


def _resolve(photo_result, risks):
    """(row of the advice table to use, sentence describing the photo)."""
    if isinstance(photo_result, str):
        if photo_result not in NAMES:
            raise ValueError(f"unknown photo result '{photo_result}' (for 'not sure' pass predict_image's dict)")
        return photo_result, f"The photo looks like {NAMES[photo_result]}."
    answer = photo_result["answer"]
    if answer not in ("not sure", "not_sure"):
        return _resolve(answer, risks)
    top, second = photo_result["top_class"], photo_result["second_class"]
    row = "LB" if "LB" in (top, second) else top
    if row not in NAMES:
        raise ValueError(f"unknown candidate '{row}'")
    return row, f"The photo result is not certain: it could be {NAMES[top]} or {NAMES[second]}."


def choose_advice(photo_result, risks: dict | None):
    """(advice, reason). advice is None for "Other". risks None = no weather."""
    row, reason = _resolve(photo_result, risks)
    if row == "Other":
        return None, f"{reason} {MSG_OTHER}"
    if risks is None:
        return ADVICE_NO_WEATHER[row], f"{reason} {MSG_NO_WEATHER}"
    late, early = risks["late_blight"], risks["early_blight"]
    if row == "EB":
        why = ("At least two of the next three days are wet, which favours early blight." if early == "Raised"
               else "The next three days are mostly dry, so early blight risk is normal.")
        return ADVICE_EB[early], f"{reason} {why}"
    why = {"High": "Two days in a row of cool, very humid weather are forecast, so late blight can spread fast.",
           "Medium": "At least one day of cool, very humid weather is forecast, which helps late blight.",
           "Low": "The next three days do not favour late blight."}[late]
    table = ADVICE_LB if row == "LB" else ADVICE_HEALTHY
    return table[late], f"{reason} {why}"


def _clock(t: dt.datetime) -> str:
    return f"{t.hour % 12 or 12} {'AM' if t.hour < 12 else 'PM'}"


def spray_window(hourly: dict, now: dt.datetime) -> str:
    """Earliest run of good spraying hours starting within the next 24 h, e.g. "Tomorrow 7 AM to 10 AM"."""
    times = [dt.datetime.fromisoformat(t) for t in hourly["time"]]
    wind, rain = hourly["wind_speed_10m"], hourly["precipitation"]

    def good(i):
        # spraying starts at hour i: that hour and the 4 after it are the values stamped i+1 .. i+5
        start = i + RAIN_STAMP_OFFSET_H
        ahead = rain[start:start + SPRAY_DRY_HOURS_AFTER + 1]
        return (now <= times[i] < now + dt.timedelta(hours=SPRAY_LOOKAHEAD_H)
                and SPRAY_FIRST_HOUR <= times[i].hour < SPRAY_LAST_HOUR
                and wind[i] <= SPRAY_MAX_WIND_KMH
                and len(ahead) == SPRAY_DRY_HOURS_AFTER + 1  # unknown future = not dry
                and all(r is not None and r < SPRAY_DRY_BELOW_MM for r in ahead))

    first = next((i for i in range(len(times)) if good(i)), None)
    if first is None:
        return MSG_NO_WINDOW
    last = first
    while last + 1 < len(times) and good(last + 1):
        last += 1
    day = "Today" if times[first].date() == now.date() else "Tomorrow"
    return f"{day} {_clock(times[first])} to {_clock(times[last] + dt.timedelta(hours=1))}"


def get_advice(photo_result, lat: float, lon: float) -> dict:
    """advice, reason, risks, spray_window, weather_unavailable, message, disclaimer."""
    try:
        hourly = fetch_forecast(lat, lon)
        risks = compute_risks(hourly)
    except WeatherUnavailable:
        hourly, risks = None, None
    advice, reason = choose_advice(photo_result, risks)
    window = spray_window(hourly, now_ist()) if hourly and advice in SPRAY_ADVICE else None
    messages = []
    if _resolve(photo_result, risks)[0] == "Other":
        messages.append(MSG_OTHER)
    if risks is None:
        messages.append(MSG_NO_WEATHER)
    return {"advice": advice, "reason": reason, "risks": risks, "spray_window": window,
            "weather_unavailable": risks is None, "message": " ".join(messages) or None, "disclaimer": DISCLAIMER}


def main(name: str) -> None:
    lat, lon = LOCATIONS[name]
    hourly = fetch_forecast(lat, lon)
    risks = compute_risks(hourly)
    print(f"{name} ({lat}, {lon}, approximate), from {hourly['time'][0]} IST")
    print("day  starts            temp C       humid h  blight h  rain mm  blight day  wet day")
    for d in risks["days"]:
        print(f"{d['day']:3d}  {d['start']}  {d['t_min']:4.1f}-{d['t_max']:4.1f}  {d['humid_hours']:7d}  "
              f"{d['blight_hours']:8d}  {d['rain_mm']:7.1f}  {str(d['blight_day']):10s}  {d['wet_day']}")
    print(f"late blight risk: {risks['late_blight']} | early blight risk: {risks['early_blight']}")
    print("spray window (if spraying is advised):", spray_window(hourly, now_ist()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Etawah")
