"""The backend: photo + location in, diagnosis + advice out.

    uvicorn src.api:app --port 8000          # then open http://127.0.0.1:8000/docs

The photo is handled in memory only: it is never written to disk and never logged.
"""
import base64
import io
import math
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.formparsers import MultiPartParser

from src import predict, weather
from src.data import CLASSES
from src.gradcam import gradcam, input_tensor, overlay

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024  # the file plus the form's own text around it
MIN_SIDE_PX = 100
MAX_PIXELS = 64_000_000                      # a small file can still unpack into a huge picture
FORMATS = ("JPEG", "PNG", "WEBP")
DISCLAIMER = "Decision support only, not a replacement for an agronomist"

# Starlette moves uploads over 1 MB to a temporary file on disk. Keep everything we accept in memory.
MultiPartParser.spool_max_size = MAX_BODY_BYTES

MSG_NOT_IMAGE = "Please send a photo in JPEG, PNG or WebP format."
MSG_TOO_BIG = "This photo is too big. Please send one smaller than 10 MB."
MSG_TOO_SMALL = "This photo is too small. Please take a bigger, clearer photo."
MSG_LOCATION = "We do not know this location. Please pick one from the list."
MSG_COORDS = "Please give both latitude and longitude as valid numbers."
MSG_BAD_REQUEST = "Something is missing or wrong in the request. Please send a photo and a location."

model_lock = threading.Lock()  # Grad-CAM puts hooks on the shared model: one request at a time


class LimitUploadSize:
    """Stop reading an upload once it is too big, so it can never fill the memory (or the disk)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        too_big = JSONResponse({"detail": MSG_TOO_BIG}, status_code=400)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            return await too_big(scope, receive, send)
        messages, size = [], 0  # the length header can be missing, so also count what arrives
        while True:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            if size > MAX_BODY_BYTES:
                return await too_big(scope, receive, send)
            if message["type"] != "http.request" or not message.get("more_body"):
                break

        async def replay():
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    predict.load_model()  # once, before the first request
    yield


app = FastAPI(title="BlightScan-Field", lifespan=lifespan)
app.add_middleware(LimitUploadSize)


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": MSG_BAD_REQUEST}, status_code=400)  # not FastAPI's long 422 message


def fail(message: str):
    raise HTTPException(status_code=400, detail=message)


def open_photo(data: bytes) -> Image.Image:
    """Bytes -> fully decoded picture. What counts is what PIL finds inside, not the file name."""
    if len(data) > MAX_FILE_BYTES:
        fail(MSG_TOO_BIG)
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in FORMATS + ("MPO",):  # MPO = the JPEG variant many phones write
            fail(MSG_NOT_IMAGE)
        if image.width * image.height > MAX_PIXELS:
            fail(MSG_TOO_BIG)
        if min(image.size) < MIN_SIDE_PX:
            fail(MSG_TOO_SMALL)
        image.load()  # decode now, so a broken file fails here
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - whatever PIL raises, the user sent something we cannot read
        fail(MSG_NOT_IMAGE)
    return image


def find_place(location: str | None, lat: float | None, lon: float | None):
    if lat is None and lon is None:  # the name only matters when there are no coordinates
        if location not in weather.LOCATIONS:
            fail(MSG_LOCATION)
        return weather.LOCATIONS[location]
    if lat is None or lon is None or not (math.isfinite(lat) and math.isfinite(lon)
                                          and -90 <= lat <= 90 and -180 <= lon <= 180):
        fail(MSG_COORDS)
    return lat, lon


def png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predict._model is not None}


@app.get("/locations")
def locations():
    return list(weather.LOCATIONS)


# plain "def": FastAPI runs it in a worker thread, so a slow model does not freeze the server
@app.post("/predict")
def predict_endpoint(file: UploadFile = File(...), location: str | None = Form(None),
                     lat: float | None = Form(None), lon: float | None = Form(None)):
    latitude, longitude = find_place(location, lat, lon)
    image = open_photo(file.file.read(MAX_FILE_BYTES + 1))

    heatmap = None
    with model_lock:
        result = predict.predict_image(image)
        if result["top_class"] == predict.OTHER:
            decision = "not_a_leaf"
        elif result["answer"] == predict.NOT_SURE:
            decision = "not_sure"
        else:
            decision = "sure"
            heat = gradcam(predict.load_model(), input_tensor(image), CLASSES.index(result["top_class"]))
            heatmap = png_base64(overlay(image, heat))

    photo_result = {"sure": result["top_class"], "not_a_leaf": predict.OTHER, "not_sure": result}[decision]
    # outside the lock: the weather call can take seconds
    advice = weather.get_advice(photo_result, latitude, longitude)

    return {
        "decision": decision,
        **{key: result[key] for key in ("probs", "top_class", "top_prob", "second_class", "second_prob")},
        **{key: advice[key] for key in ("advice", "reason", "message", "risks", "spray_window",
                                        "weather_unavailable")},
        "safety_note": advice["disclaimer"],  # "Follow the product label..." goes with every advice
        "disclaimer": DISCLAIMER,
        "heatmap_png_base64": heatmap,
    }
