"""Tests for src/api.py. No internet (fake forecast), validation leaf photos only.

    python -m unittest tests.test_api -v
"""
import base64
import datetime as dt
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src import api, predict, weather
from src.data import read_splits, resized_path

NOW = dt.datetime(2026, 12, 19, 4, 0)
KEYS = {"decision", "probs", "top_class", "top_prob", "second_class", "second_prob", "advice", "reason",
        "message", "risks", "spray_window", "weather_unavailable", "safety_note", "disclaimer",
        "heatmap_png_base64"}


def fake_forecast(lat, lon):
    hours = 92
    return {"time": [(NOW + dt.timedelta(hours=i)).isoformat(timespec="minutes") for i in range(hours)],
            "temperature_2m": [20.0] * hours, "relative_humidity_2m": [95] * hours,
            "precipitation": [0.0] * hours, "wind_speed_10m": [5.0] * hours}


def image_bytes(size=(300, 300), fmt="JPEG", noise=False):
    pixels = np.random.default_rng(42).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8) if noise else None
    image = Image.fromarray(pixels) if noise else Image.new("RGB", size, (60, 120, 40))
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


def forced(top, second, answer, p1=0.55, p2=0.40):
    probs = dict.fromkeys(("EB", "Healthy", "LB", "Other"), (1 - p1 - p2) / 2)
    probs.update({top: p1, second: p2})
    return {"probs": probs, "top_class": top, "top_prob": p1, "second_class": second, "second_prob": p2,
            "answer": answer}


@patch.object(weather, "now_ist", lambda: NOW)
@patch.object(weather, "fetch_forecast", fake_forecast)
class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(api.app)
        cls.client = cls.context.__enter__()  # runs the start-up code (loads the model)
        row = next(r for r in read_splits("val") if r["class"] == "EB")
        cls.leaf = resized_path(row["image_path"]).read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def post(self, data=None, name="leaf.jpg", **form):
        form = form or {"location": "Etawah"}
        return self.client.post("/predict", files={"file": (name, self.leaf if data is None else data)}, data=form)

    def assert_400(self, response, message):
        self.assertEqual((response.status_code, response.json().get("detail")), (400, message))

    def test_health_and_locations(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model_loaded": True})
        self.assertEqual(self.client.get("/locations").json(), list(weather.LOCATIONS))

    def test_valid_leaf_photo(self):
        body = self.post().json()
        self.assertEqual(set(body), KEYS)
        self.assertEqual((body["decision"], body["top_class"], body["advice"]), ("sure", "EB", "Spray soon"))
        self.assertEqual(body["disclaimer"], api.DISCLAIMER)
        self.assertEqual(body["safety_note"], weather.DISCLAIMER)
        self.assertFalse(body["weather_unavailable"])
        heatmap = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png_base64"])))
        self.assertEqual(heatmap.format, "PNG")

    def test_type_is_decided_by_content_not_name(self):
        for fmt in ("PNG", "WEBP"):
            self.assertEqual(self.post(image_bytes(fmt=fmt), "x.txt").status_code, 200, fmt)
        self.assert_400(self.post(b"this is not a picture", "photo.jpg"), api.MSG_NOT_IMAGE)
        self.assert_400(self.post(image_bytes(fmt="GIF"), "photo.jpg"), api.MSG_NOT_IMAGE)
        self.assert_400(self.post(self.leaf[: len(self.leaf) // 2]), api.MSG_NOT_IMAGE)  # cut-off file

    def test_too_big(self):
        self.assert_400(self.post(b"0" * (api.MAX_FILE_BYTES + 1)), api.MSG_TOO_BIG)      # just over 10 MB
        self.assert_400(self.post(b"0" * (api.MAX_BODY_BYTES + 100)), api.MSG_TOO_BIG)    # stopped while reading

    def test_tiny_image(self):
        self.assert_400(self.post(image_bytes((99, 400))), api.MSG_TOO_SMALL)
        self.assertEqual(self.post(image_bytes((100, 400))).status_code, 200)

    def test_location(self):
        self.assert_400(self.post(location="Delhi"), api.MSG_LOCATION)
        self.assert_400(self.post(location="Etawah", lat="26.0"), api.MSG_COORDS)
        self.assert_400(self.post(lat="200", lon="79"), api.MSG_COORDS)
        self.assert_400(self.post(lat="abc", lon="79"), api.MSG_BAD_REQUEST)
        self.assert_400(self.client.post("/predict", data={"location": "Etawah"}), api.MSG_BAD_REQUEST)
        with patch.object(weather, "fetch_forecast", wraps=fake_forecast) as fetch:
            self.assertEqual(self.post(location="Etawah", lat="25.5", lon="80.5").status_code, 200)
        fetch.assert_called_once_with(25.5, 80.5)

    def test_unknown_name_is_ignored_when_coordinates_are_given(self):
        with patch.object(weather, "fetch_forecast", wraps=fake_forecast) as fetch:
            self.assertEqual(self.post(location="Saifai", lat="26.96", lon="78.96").status_code, 200)
        fetch.assert_called_once_with(26.96, 78.96)

    def test_weather_failure_still_answers(self):
        with patch.object(weather, "fetch_forecast", side_effect=weather.WeatherUnavailable("offline")):
            response = self.post()
        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual((body["weather_unavailable"], body["risks"], body["spray_window"]), (True, None, None))
        self.assertEqual(body["advice"], "Monitor")

    def test_not_sure_has_no_heatmap(self):
        with patch.object(predict, "predict_image", return_value=forced("EB", "LB", "not sure")):
            body = self.post().json()
        self.assertEqual((body["decision"], body["heatmap_png_base64"]), ("not_sure", None))
        self.assertEqual(body["advice"], "Spray now")  # LB is a candidate, and the fake forecast is High risk

    def test_other_is_not_a_leaf_even_when_unsure(self):
        for answer in ("Other", "not sure"):
            with patch.object(predict, "predict_image", return_value=forced("Other", "LB", answer)):
                body = self.post().json()
            self.assertEqual((body["decision"], body["advice"], body["heatmap_png_base64"]),
                             ("not_a_leaf", None, None))
            self.assertIn("single potato leaf", body["message"])

    def test_upload_never_goes_to_disk(self):
        data = image_bytes((900, 900), "PNG", noise=True)  # over Starlette's usual 1 MB limit
        self.assertGreater(len(data), 2 * 1024 * 1024)
        with patch.object(tempfile.SpooledTemporaryFile, "rollover", side_effect=AssertionError("written to disk")):
            self.assertEqual(self.post(data).status_code, 200)


if __name__ == "__main__":
    unittest.main()
