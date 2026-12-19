"""Tests for the text logic in streamlit_app.py. No server, no internet.

    python -m unittest tests.test_ui_helpers -v
"""
import unittest
from unittest.mock import patch

import requests

from streamlit_app import (ASSETS, CHIP_COLOURS, bar_position, weather_icon, confidence_chip, day_bar_note, day_bar_rows, parse_window, spray_text, temp_range)
from ui_icons import PATHS, icon
from streamlit_app import (MSG_NO_PLACE_FOUND, MSG_SEARCH_FAILED, SAMPLE_DIR, SAMPLES, advice_style, chip_label, class_name,
                           confidence_words, day_cards, describe_result, find_places, look_alike_note, place_label, result_text,
                           what_to_do, why_advice)

SURE = {"decision": "sure", "top_class": "LB", "top_prob": 0.93, "second_class": "EB", "second_prob": 0.05,
        "advice": "Spray now"}
NOT_SURE = {"decision": "not_sure", "top_class": "LB", "top_prob": 0.58, "second_class": "EB", "second_prob": 0.35,
            "advice": "Spray soon"}
NOT_A_LEAF = {"decision": "not_a_leaf", "top_class": "Other", "top_prob": 0.90, "second_class": "LB",
              "second_prob": 0.06, "advice": None}


class TextTest(unittest.TestCase):
    def test_sure(self):
        self.assertEqual(describe_result(SURE), "Late blight (93%)")
        self.assertEqual(describe_result({**SURE, "top_class": "Healthy"}), "Healthy (93%)")
        self.assertEqual(describe_result({**SURE, "top_prob": 0.99999}), "Late blight (over 99%)")

    def test_not_sure(self):
        self.assertEqual(describe_result(NOT_SURE),
                         "Probably late blight (58%), could also be early blight (35%)")

    def test_not_a_leaf(self):
        text = describe_result(NOT_A_LEAF)
        self.assertIn("clear photo of a single potato leaf", text)
        self.assertNotIn("%", text)

    def test_class_name(self):
        self.assertEqual([class_name(c) for c in ("EB", "LB", "Healthy")], ["Early blight", "Late blight", "Healthy"])

    def test_advice_style(self):
        expected = {"Spray now": "error", "Spray soon": "warning", "Monitor closely": "info", "Monitor": "info",
                    "No action": "success"}
        self.assertEqual({a: advice_style(a) for a in expected}, expected)
        self.assertEqual(advice_style(SURE["advice"]), "error")
        self.assertEqual(advice_style(NOT_SURE["advice"]), "warning")

    def test_place_label(self):
        self.assertEqual(place_label({"name": "Saifai", "admin2": "Etawah", "admin1": "Uttar Pradesh"}),
                         "Saifai, Etawah, Uttar Pradesh")
        self.assertEqual(place_label({"name": "Saifai", "admin1": "Uttar Pradesh"}), "Saifai, Uttar Pradesh")


def day(hours, rain=0.0, wet=False):
    return {"humid_hours": hours, "t_min": 8.4, "t_max": 21.6, "blight_hours": hours, "blight_day": hours >= 6, "rain_mm": rain, "wet_day": wet}


def with_weather(body, days, late="High", early="Normal"):
    return {**body, "weather_unavailable": False,
            "risks": {"late_blight": late, "early_blight": early, "days": days}}


class PageTextTest(unittest.TestCase):
    def test_confidence_words(self):
        self.assertEqual([confidence_words(p) for p in (0.99, 0.95, 0.949, 0.70)],
                         ["Very sure", "Very sure", "Fairly sure", "Fairly sure"])

    def test_result_text(self):
        self.assertEqual([result_text({**SURE, "top_class": c})[0] for c in ("LB", "EB", "Healthy")],
                         ["Late blight found", "Early blight found", "Looks healthy"])
        self.assertEqual(result_text(NOT_SURE), ("Not sure", "It is more likely late blight, but it could also be early blight. "
                                                             "Please take a closer, clearer photo."))
        self.assertIn("more likely healthy, but it could also be late blight", result_text({**NOT_SURE, "top_class": "Healthy",
                                                              "second_class": "LB"})[1])
        self.assertEqual(result_text({**NOT_SURE, "second_class": "Other"})[1], "Please take a closer, clearer photo.")
        self.assertIn("single potato leaf", result_text(NOT_A_LEAF)[1])
        for body in (SURE, NOT_SURE, NOT_A_LEAF):
            self.assertNotIn("%", " ".join(result_text(body)))

    def test_look_alike_note(self):
        for body in (SURE, {**SURE, "top_class": "EB"}, NOT_SURE,
                     {**NOT_SURE, "top_class": "Healthy", "second_class": "LB"}):
            self.assertIn("Early and late blight can look alike.", look_alike_note(body))
        for body in ({**SURE, "top_class": "Healthy"}, NOT_A_LEAF,
                     {**NOT_SURE, "top_class": "Healthy", "second_class": "Other"}):
            self.assertIsNone(look_alike_note(body))

    def test_why_late_blight(self):
        text = why_advice(with_weather(SURE, [day(13), day(13), day(2)]))
        self.assertIn("13 in the next 24 hours, 13 on day 2.", text)
        self.assertNotIn("day 3", text)
        self.assertIn("spreads fast", text)
        self.assertIn("less likely", why_advice(with_weather(SURE, [day(0)] * 3, late="Low")))

    def test_why_early_blight(self):
        eb = {**SURE, "top_class": "EB"}
        self.assertIn("2 of the next 3 days are wet",
                      why_advice(with_weather(eb, [day(0, wet=True), day(0, wet=True), day(0)], early="Raised")))
        self.assertIn("None of the next 3 days is wet", why_advice(with_weather(eb, [day(0)] * 3)))

    def test_why_not_sure_follows_late_blight_and_no_weather(self):
        body = {**NOT_SURE, "top_class": "EB", "second_class": "LB"}
        self.assertIn("possible late blight", why_advice(with_weather(body, [day(8)] * 3)))
        self.assertIn("uses the photo only", why_advice({**SURE, "weather_unavailable": True, "risks": None}))

    def test_what_to_do(self):
        self.assertIn("destroy them away from the field", what_to_do(SURE)[0])
        self.assertIn("every few days", what_to_do({**SURE, "top_class": "Healthy"})[0])
        self.assertNotIn("destroy", " ".join(what_to_do(NOT_SURE)))
        self.assertEqual(what_to_do(NOT_A_LEAF), [])

    def test_chip_label(self):
        self.assertEqual(chip_label("Late blight", "High"), "Late blight spread risk: High")
        self.assertEqual(chip_label("Early blight", "Raised"), "Early blight spread risk: Raised")

    def test_day_cards(self):
        cards = day_cards([day(6), day(5, rain=2.34), day(0)])
        self.assertEqual([c["title"] for c in cards], ["Next 24 hours", "Day 2", "Day 3"])
        self.assertEqual([c["verdict"] for c in cards], ["Blight can spread", "Blight unlikely to spread", "Blight unlikely to spread"])
        self.assertEqual([c["rain"] for c in cards], ["No rain", "2.3 mm rain", "No rain"])

    def test_sample_photos_exist(self):
        for _, name in SAMPLES:
            self.assertTrue((SAMPLE_DIR / name).is_file(), name)


class DashboardTest(unittest.TestCase):
    def test_confidence_chip(self):
        self.assertEqual(confidence_chip({**SURE, "top_prob": 0.99}), "Very sure")
        self.assertEqual(confidence_chip(SURE), "Fairly sure")
        self.assertIsNone(confidence_chip(NOT_SURE))

    def test_spray_text(self):
        body = {"spray_window": "Today 3 PM to 6 PM", "advice": "Spray now"}
        self.assertEqual(spray_text(body), "Today 3 PM to 6 PM")
        for advice in ("Monitor", "Monitor closely", "No action"):
            self.assertEqual(spray_text({"spray_window": None, "advice": advice}), "No spraying needed")
        for advice in ("Spray now", "Spray soon"):  # no forecast: never say spraying is not needed
            self.assertEqual(spray_text({"spray_window": None, "advice": advice}),
                             "Check the weather before you spray")

    def test_parse_window(self):
        self.assertEqual(parse_window("Today 3 PM to 6 PM"), ("Today", 15, 18))
        self.assertEqual(parse_window("Tomorrow 6 AM to 12 PM"), ("Tomorrow", 6, 12))
        self.assertIsNone(parse_window("No good spraying window in the next 24 hours, check again later"))
        self.assertIsNone(parse_window(None))

    def test_day_bar(self):
        self.assertEqual([bar_position(h) for h in (6, 12, 18)], [0, 50, 100])
        self.assertEqual(day_bar_rows("Today 3 PM to 6 PM", 12), [{"label": "Today", "span": (75, 25), "now": 50}])
        for hour in (9, 19):  # window tomorrow: no "now" marker, whatever the time
            self.assertEqual(day_bar_rows("Tomorrow 6 AM to 9 AM", hour),
                             [{"label": "Tomorrow", "span": (0, 25), "now": None}])
        self.assertEqual(day_bar_rows(None, 9), [{"label": "Today", "span": None, "now": None}])

    def test_day_bar_note(self):
        today = day_bar_note(day_bar_rows("Today 3 PM to 6 PM", 12), "12:00 PM")
        self.assertIn("Now 12:00 PM (orange line)", today)
        for window in ("Tomorrow 6 AM to 9 AM", None):
            note = day_bar_note(day_bar_rows(window, 12), "12:00 PM")
            self.assertNotIn("orange", note)
            self.assertNotIn("Now", note)

    def test_weather_icon(self):
        self.assertEqual(weather_icon(day(10, rain=0.2)), "rain")
        self.assertEqual(weather_icon(day(6)), "fog")
        self.assertEqual(weather_icon({**day(0), "humid_hours": 7}), "fog")  # humid but too warm for blight
        self.assertEqual(weather_icon(day(3)), "partly")
        self.assertEqual(weather_icon(day(0)), "sun")
        for name in ("rain", "fog", "partly", "sun"):
            self.assertIn(name, PATHS)

    def test_chip_colours(self):
        self.assertEqual(CHIP_COLOURS, {"High": "red", "Medium": "orange", "Raised": "orange", "Low": "green",
                                        "Normal": "green"})

    def test_temp_range(self):
        self.assertEqual(temp_range(day(6)), "8\u201322 \u00b0C")

    def test_icons_and_art(self):
        for name in PATHS:
            self.assertTrue(icon(name).startswith("<svg") and icon(name).endswith("</svg>"), name)
        for file_name in ("hero.png", "favicon.png", "style.css"):
            self.assertTrue((ASSETS / file_name).is_file(), file_name)


@patch("streamlit_app.requests.get")
class PlaceSearchTest(unittest.TestCase):
    def test_suggestions(self, get):
        get.return_value.json.return_value = {"results": [
            {"name": "Karhal", "admin2": "Mainpuri district", "admin1": "Uttar Pradesh",
             "latitude": 27.0, "longitude": 78.94},
            {"name": "Karhal", "admin1": "Gujarat", "latitude": 22.5, "longitude": 72.5}]}
        found, message = find_places(" Karhal ")
        self.assertIsNone(message)
        self.assertEqual(found, [("Karhal, Mainpuri district, Uttar Pradesh", {"lat": 27.0, "lon": 78.94}),
                                 ("Karhal, Gujarat", {"lat": 22.5, "lon": 72.5})])
        get.assert_called_once_with("https://geocoding-api.open-meteo.com/v1/search",
                                    params={"name": "Karhal", "count": 10, "language": "en", "countryCode": "IN"},
                                    timeout=10)

    def test_duplicates_are_dropped(self, get):
        def place(district, lat, lon, name="Karhal"):
            return {"name": name, "admin2": district, "admin1": "UP", "latitude": lat, "longitude": lon}

        get.return_value.json.return_value = {"results": [
            place("A", 27.00, 78.00),
            place("A", 25.00, 80.00),                # same label, far away: dropped
            place("B", 27.04, 78.04),                # same name, close: dropped
            place("C", 27.04, 78.20),                # same name, only latitude close: kept
            place("D", 27.00, 78.00, "Karhali")]}    # other name, same spot: kept
        found, _ = find_places("Karhal")
        self.assertEqual([label for label, _ in found], ["Karhal, A, UP", "Karhal, C, UP", "Karhali, D, UP"])
        self.assertEqual(found[0][1], {"lat": 27.00, "lon": 78.00})

    def test_under_three_letters_does_not_call(self, get):
        self.assertEqual(find_places("Ka "), ([], None))
        get.assert_not_called()

    def test_nothing_found(self, get):
        get.return_value.json.return_value = {"generationtime_ms": 0.5}  # no "results" key
        self.assertEqual(find_places("zzzz"), ([], MSG_NO_PLACE_FOUND))

    def test_service_fails(self, get):
        get.side_effect = requests.Timeout()
        self.assertEqual(find_places("Karhal"), ([], MSG_SEARCH_FAILED))


if __name__ == "__main__":
    unittest.main()
