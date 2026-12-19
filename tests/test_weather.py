"""Tests for src/weather.py. No internet: fake hourly data, requests.get is replaced.

    python -m unittest tests.test_weather -v
"""
import datetime as dt
import unittest
from unittest.mock import patch

import requests

from src import weather as w

START = dt.datetime(2026, 12, 19, 0, 0)  # midnight, so index = hour of day on day 1


def fake(hours=96, start=START, temp=20.0, rh=50, rain=0.0, wind=5.0):
    """A dry, calm forecast; tests then change single hours."""
    return {"time": [(start + dt.timedelta(hours=i)).isoformat(timespec="minutes") for i in range(hours)],
            "temperature_2m": [temp] * hours, "relative_humidity_2m": [rh] * hours,
            "precipitation": [rain] * hours, "wind_speed_10m": [wind] * hours}


def humid(hourly, day, hours, temp=20.0):
    """Make the first `hours` hours of day 1, 2 or 3 humid."""
    for i in range((day - 1) * 24, (day - 1) * 24 + hours):
        hourly["relative_humidity_2m"][i] = 95
        hourly["temperature_2m"][i] = temp
    return hourly


def risks(late="Low", early="Normal"):
    return {"late_blight": late, "early_blight": early, "days": []}


def not_sure(top, second):
    return {"answer": "not sure", "top_class": top, "second_class": second}


class AdviceTableTest(unittest.TestCase):
    def check(self, photo, late, early, expected):
        self.assertEqual(w.choose_advice(photo, risks(late, early))[0], expected, (photo, late, early))

    def test_every_row(self):
        for early in ("Raised", "Normal"):  # LB and Healthy depend on late blight risk only
            self.check("LB", "High", early, "Spray now")
            self.check("LB", "Medium", early, "Spray soon")
            self.check("LB", "Low", early, "Spray soon")
            self.check("Healthy", "High", early, "Monitor closely")
            self.check("Healthy", "Medium", early, "Monitor")
            self.check("Healthy", "Low", early, "No action")
        for late in ("High", "Medium", "Low"):  # EB depends on early blight risk only
            self.check("EB", late, "Raised", "Spray soon")
            self.check("EB", late, "Normal", "Monitor")

    def test_not_sure(self):
        self.check(not_sure("EB", "LB"), "High", "Normal", "Spray now")          # LB second: LB row
        self.check(not_sure("LB", "Healthy"), "Low", "Normal", "Spray soon")
        self.check(not_sure("Healthy", "EB"), "High", "Raised", "Monitor closely")  # top candidate
        self.check(not_sure("EB", "Healthy"), "High", "Raised", "Spray soon")
        self.check(not_sure("Other", "LB"), "High", "Normal", "Spray now")
        self.check(not_sure("Other", "EB"), "High", "Raised", None)
        self.assertIn("not certain", w.choose_advice(not_sure("EB", "LB"), risks())[1])

    def test_confident_predict_dict_and_bad_input(self):
        self.check({"answer": "EB", "top_class": "EB", "second_class": "LB"}, "High", "Normal", "Monitor")
        with self.assertRaises(ValueError):
            w.choose_advice("not_sure", risks())

    def test_other(self):
        advice, reason = w.choose_advice("Other", risks("High", "Raised"))
        self.assertIsNone(advice)
        self.assertIn("single potato leaf", reason)


class RiskTest(unittest.TestCase):
    def test_five_versus_six_blight_hours(self):
        five = w.compute_risks(humid(fake(), 1, 5))
        six = w.compute_risks(humid(fake(), 1, 6))
        self.assertEqual((five["days"][0]["blight_day"], five["late_blight"]), (False, "Low"))
        self.assertEqual((six["days"][0]["blight_day"], six["late_blight"]), (True, "Medium"))

    def test_temperature_and_humidity_limits(self):
        for temp, expected in ((7.1, 0), (7.2, 6), (26.6, 6), (26.7, 0)):
            self.assertEqual(w.compute_risks(humid(fake(), 1, 6, temp))["days"][0]["blight_hours"], expected, temp)
        self.assertEqual(w.compute_risks(fake(rh=89))["days"][0]["blight_hours"], 0)
        self.assertEqual(w.compute_risks(fake(rh=90))["days"][0]["blight_hours"], 24)

    def test_consecutive_versus_not(self):
        for days, expected in (((1, 2), "High"), ((2, 3), "High"), ((1, 3), "Medium")):
            hourly = fake()
            for d in days:
                humid(hourly, d, 6)
            self.assertEqual(w.compute_risks(hourly)["late_blight"], expected, days)

    def test_wet_day_by_rain_only(self):
        hourly = fake()
        for i in range(10):
            hourly["precipitation"][i] = 0.1        # exactly 1.0 mm on day 1
        hourly["precipitation"][30] = 0.9           # 0.9 mm on day 2: not wet
        r = w.compute_risks(hourly)
        self.assertEqual([d["wet_day"] for d in r["days"]], [True, False, False])
        self.assertEqual(r["early_blight"], "Normal")
        hourly["precipitation"][50] = 1.0           # second wet day
        r = w.compute_risks(hourly)
        self.assertEqual((r["early_blight"], r["late_blight"]), ("Raised", "Low"))

    def test_only_72_hours_count(self):
        hourly = fake()
        for i in range(72, 96):
            hourly["relative_humidity_2m"][i] = 99
        self.assertEqual(w.compute_risks(hourly)["late_blight"], "Low")
        with self.assertRaises(ValueError):
            w.compute_risks(fake(hours=71))


class SprayWindowTest(unittest.TestCase):
    NOW = START.replace(hour=4)

    def windy(self):
        return fake(wind=30.0)

    def calm(self, hourly, *hours):
        for i in hours:
            hourly["wind_speed_10m"][i] = 15.0  # exactly the limit is allowed
        return hourly

    def test_picks_earliest_run(self):
        hourly = self.calm(self.windy(), 7, 8, 9, 13, 14, 15, 16)
        self.assertEqual(w.spray_window(hourly, self.NOW), "Today 7 AM to 10 AM")

    def test_ignores_night_and_past(self):
        hourly = self.calm(self.windy(), 4, 5, 18, 19, 20)  # calm only at night
        self.assertEqual(w.spray_window(hourly, self.NOW), w.MSG_NO_WINDOW)
        self.assertEqual(w.spray_window(fake(), self.NOW), "Today 6 AM to 6 PM")
        self.assertEqual(w.spray_window(fake(), START.replace(hour=10, minute=40)), "Today 11 AM to 6 PM")
        self.assertEqual(w.spray_window(fake(), START.replace(hour=20)), "Tomorrow 6 AM to 6 PM")

    def rain_at(self, stamp, mm=0.5):
        hourly = fake()
        hourly["precipitation"][stamp] = mm  # the value stamped T is the rain between T-1 and T
        return w.spray_window(hourly, self.NOW)

    def test_rain_in_following_hours_blocks(self):
        # a start at H checks the stamps H+1..H+5, so rain stamped 14:00 blocks starts 9..13
        self.assertEqual(self.rain_at(14, 0.1), "Today 6 AM to 9 AM")
        self.assertEqual(self.rain_at(14, 0.05), "Today 6 AM to 6 PM")  # below 0.1 = no rain

    def test_rain_timestamp_offset_boundaries(self):
        # stamped 06:00 = rain from 5 to 6, already over when spraying starts at 6
        self.assertEqual(self.rain_at(6), "Today 6 AM to 6 PM")
        # stamped 11:00 (= 10 to 11) is the last hour checked for a 6 AM start (H+5) ...
        self.assertEqual(self.rain_at(11), "Today 11 AM to 6 PM")
        # ... and stamped 12:00 is just beyond it
        self.assertEqual(self.rain_at(12), "Today 6 AM to 7 AM")

    def test_never_starts_before_3_pm(self):
        now = START.replace(hour=15)
        # the whole day is good, the morning included: the answer must still begin at 3 PM
        self.assertEqual(w.spray_window(fake(), now), "Today 3 PM to 6 PM")
        # only this morning is calm (already past), so there is nothing to offer
        self.assertEqual(w.spray_window(self.calm(self.windy(), 7, 8, 9, 13, 14), now), w.MSG_NO_WINDOW)
        # every single calm hour of today: a window is returned only for hours from 3 PM on
        for hour in range(24):
            out = w.spray_window(self.calm(self.windy(), hour), now)
            if 15 <= hour < 18:
                self.assertTrue(out.startswith(f"Today {hour - 12} PM to "), (hour, out))
            else:
                self.assertEqual(out, w.MSG_NO_WINDOW, hour)

    def test_after_6_pm_picks_next_morning_or_nothing(self):
        now = START.replace(hour=19)
        self.assertEqual(w.spray_window(fake(), now), "Tomorrow 6 AM to 6 PM")
        # calm now, this evening and tomorrow 8-10 AM: only tomorrow morning counts
        hourly = self.calm(self.windy(), 19, 20, 23, 32, 33)
        self.assertEqual(w.spray_window(hourly, now), "Tomorrow 8 AM to 10 AM")
        # calm only this evening and tonight
        self.assertEqual(w.spray_window(self.calm(self.windy(), 19, 20, 21, 26), now), w.MSG_NO_WINDOW)

    def test_no_window_beyond_24_hours(self):
        hourly = self.calm(self.windy(), 30)  # 6 AM tomorrow is more than 24 h after 4 AM today
        self.assertEqual(w.spray_window(hourly, self.NOW), w.MSG_NO_WINDOW)


class FakeReply:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


@patch.object(w, "now_ist", lambda: START.replace(hour=4, minute=30))
class FetchAndAdviceTest(unittest.TestCase):
    def test_fetch_starts_at_current_hour(self):
        with patch.object(w.requests, "get", return_value=FakeReply({"hourly": fake()})) as get:
            hourly = w.fetch_forecast(26.78, 79.02)
        self.assertEqual(hourly["time"][0], "2026-12-19T04:00")
        self.assertEqual(len(hourly["time"]), 92)
        self.assertEqual(get.call_args.kwargs["timeout"], 10)
        params = get.call_args.kwargs["params"]
        self.assertEqual((params["wind_speed_unit"], params["timezone"], params["forecast_days"]),
                         ("kmh", "Asia/Kolkata", 4))

    def test_fetch_failures(self):
        with patch.object(w.requests, "get", side_effect=requests.Timeout):
            with self.assertRaises(w.WeatherUnavailable):
                w.fetch_forecast(0, 0)
        holes = fake()
        holes["temperature_2m"][10] = None
        for body in ({}, {"hourly": {}}, {"hourly": holes}, {"hourly": fake(hours=48)}, None):
            with patch.object(w.requests, "get", return_value=FakeReply(body)):
                with self.assertRaises(w.WeatherUnavailable):
                    w.fetch_forecast(0, 0)

    def test_get_advice_with_weather(self):
        hourly = humid(humid(fake(), 1, 12), 2, 12)
        with patch.object(w, "fetch_forecast", return_value=hourly):
            out = w.get_advice("LB", 26.78, 79.02)
            healthy = w.get_advice("Healthy", 26.78, 79.02)
        self.assertEqual((out["advice"], out["weather_unavailable"], out["message"]), ("Spray now", False, None))
        self.assertEqual(out["spray_window"], "Today 6 AM to 6 PM")
        self.assertEqual(out["disclaimer"], w.DISCLAIMER)
        self.assertIsNone(healthy["spray_window"])  # no spraying advised

    def test_fallback_when_fetch_raises(self):
        with patch.object(w, "fetch_forecast", side_effect=w.WeatherUnavailable("offline")):
            for photo, expected in (("LB", "Spray soon"), ("EB", "Monitor"), ("Healthy", "No action"),
                                    (not_sure("EB", "LB"), "Spray soon"), ("Other", None)):
                out = w.get_advice(photo, 26.78, 79.02)
                self.assertEqual(out["advice"], expected, photo)
                self.assertTrue(out["weather_unavailable"])
                self.assertIsNone(out["spray_window"])
                self.assertIsNone(out["risks"])
                self.assertIn(w.MSG_NO_WEATHER, out["message"])
                self.assertEqual(out["disclaimer"], w.DISCLAIMER)


if __name__ == "__main__":
    unittest.main()
