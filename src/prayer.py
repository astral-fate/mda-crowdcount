"""Prayer times for Madinah (Umm al-Qura method), pure date/clock features -> rule-safe.
Fajr: sun 18.5 deg below horizon; Dhuhr: solar noon; Asr: shadow = 1x (Shafi'i/Umm al-Qura);
Maghrib: sunset; Isha: Maghrib + 90 min. Times returned as minute_of_day, UTC+3."""
import math
from datetime import date

import numpy as np
import pandas as pd

LAT, LON, TZ = 24.4672, 39.6111, 3.0
NAMES = ["fajr", "dhuhr", "asr", "maghrib", "isha"]


def _sun(jd):
    d = jd - 2451545.0
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    L = math.radians((q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)) % 360)
    e = math.radians(23.439 - 0.00000036 * d)
    decl = math.asin(math.sin(e) * math.sin(L))
    ra = math.degrees(math.atan2(math.cos(e) * math.sin(L), math.cos(L))) / 15.0
    eqt = q / 15.0 - (ra % 24)
    if eqt > 12: eqt -= 24
    if eqt < -12: eqt += 24
    return decl, eqt


def _hour_angle(decl, alt_deg):
    lat = math.radians(LAT)
    x = (math.sin(math.radians(alt_deg)) - math.sin(lat) * math.sin(decl)) / (math.cos(lat) * math.cos(decl))
    return math.degrees(math.acos(max(-1, min(1, x)))) / 15.0


def prayer_times(day: date) -> dict:
    jd = day.toordinal() + 1721424.5 - LON / 360.0
    decl, eqt = _sun(jd)
    noon = 12 + TZ - LON / 15.0 - eqt
    asr_alt = math.degrees(math.atan(1.0 / (1 + math.tan(abs(math.radians(LAT) - decl)))))
    t = {
        "fajr": noon - _hour_angle(decl, -18.5),
        "dhuhr": noon + 2 / 60,  # small safety margin as in published tables
        "asr": noon + _hour_angle(decl, asr_alt),
        "maghrib": noon + _hour_angle(decl, -0.833) + 1 / 60,
    }
    t["isha"] = t["maghrib"] + 1.5
    return {k: v * 60 for k, v in t.items()}


def prayer_features(day_str: str, minutes, weekday: str) -> pd.DataFrame:
    """for each minute_of_day: signed minutes to the nearest prayer, minutes since last / until next,
    index of next prayer, and Jumu'ah flag (Friday dhuhr is the Jumu'ah prayer)."""
    pt = prayer_times(date.fromisoformat(day_str))
    times = np.array([pt[n] for n in NAMES])
    m = np.asarray(minutes, dtype=float)
    diff = m[:, None] - times[None, :]  # + after prayer
    since = np.where(diff >= 0, diff, np.inf).min(1)
    until = np.where(diff < 0, -diff, np.inf).min(1)
    nearest = np.abs(diff).argmin(1)
    out = pd.DataFrame({
        "pr_since": np.where(np.isinf(since), 999, since),
        "pr_until": np.where(np.isinf(until), 999, until),
        "pr_near": diff[np.arange(len(m)), nearest],
        "pr_id": nearest,
        "pr_jumuah": ((nearest == 1) & (weekday == "Fri")).astype(int),
    }, index=m.astype(int))
    for i, n in enumerate(NAMES):
        out[f"pr_{n}"] = diff[:, i]
    return out


if __name__ == "__main__":
    for d in ["2026-09-04", "2026-09-18", "2026-09-19"]:
        print(d, {k: f"{int(v // 60):02d}:{int(v % 60):02d}" for k, v in prayer_times(date.fromisoformat(d)).items()})
