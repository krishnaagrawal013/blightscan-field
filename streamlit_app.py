"""The web page. It only talks to the FastAPI backend; the model does not run here.

    streamlit run streamlit_app.py          # backend address: env var API_URL

The photo is kept in memory only, here and in the backend.
"""
import base64
import html
import io
import os
import re
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageOps
from streamlit_searchbox import st_searchbox

from src.weather import DISCLAIMER as SAFETY_NOTE  # the fixed safety note for the footer
from src.weather import WET_DAY_MIN_HUMID_HOURS, SPRAY_ADVICE, SPRAY_FIRST_HOUR, SPRAY_LAST_HOUR, now_ist
from ui_icons import icon

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TIMEOUT_S = 60
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
GEOCODE_TIMEOUT_S = 10
MIN_SEARCH_LETTERS = 3
SAME_PLACE_DEG = 0.05  # same name this close (lat and lon) is the same place
ASSETS = Path(__file__).parent / "assets"
SAMPLE_DIR = ASSETS / "samples"
SAMPLES = (("Late blight", "late_blight.jpg"), ("Early blight", "early_blight.jpg"), ("Healthy", "healthy.jpg"))
DISCLAIMER = "Decision support only, not a replacement for an agronomist"  # same text as the backend's
VERY_SURE_FROM = 0.95  # wording only: the backend decides sure / not sure

NAMES = {"EB": "Early blight", "LB": "Late blight", "Healthy": "Healthy", "Other": "Not a potato leaf"}
STYLES = {"Spray now": "error", "Spray soon": "warning", "Monitor closely": "info", "Monitor": "info",
          "No action": "success"}
RESULTS = {"LB": ("Late blight found", "This disease can spread very quickly in cool, humid weather."),
           "EB": ("Early blight found", "This disease makes brown spots and slowly weakens the plant."),
           "Healthy": ("Looks healthy", "We see no sign of blight on this leaf.")}
CHIP_COLOURS = {"High": "red", "Raised": "orange", "Medium": "orange", "Low": "green", "Normal": "green"}
DAY_TITLES = ("Next 24 hours", "Day 2", "Day 3")

MSG_UNREACHABLE = "The service is not reachable. Please try again in a minute."
MSG_PLACE_FIRST = "Choose your place first, so we can read the weather there."
PHOTO_TIPS = ("Photograph one leaf, not the whole plant.",
              "Use daylight, without the flash.",
              "Hold the phone close, so the leaf fills most of the picture.",
              "Keep the phone steady so the spots are sharp.")
MSG_LOOK_ALIKE = "Early and late blight can look alike. If you are unsure, ask your local agriculture officer."
MSG_NOT_A_LEAF = "Please upload a clear photo of a single potato leaf."
MSG_NO_WEATHER = "Weather unavailable, advice is based on the photo only."
MSG_NO_PLACE_FOUND = "No place found. Try a nearby town."
MSG_SEARCH_FAILED = "Place search is unavailable right now. Please try again."


class ServiceError(Exception):
    """The message is ready to show to the user."""


# ---------------- text logic: small pure functions ----------------
def class_name(code: str) -> str:
    return NAMES.get(code, code)


def percent(p: float) -> str:
    return "over 99%" if p >= 0.995 else f"{p:.0%}"  # never claim "100%"


def describe_result(body: dict) -> str:
    """One-line headline with percentages (not shown on the page)."""
    if body["decision"] == "not_a_leaf":
        return MSG_NOT_A_LEAF
    top = class_name(body["top_class"])
    if body["decision"] == "sure":
        return f"{top} ({percent(body['top_prob'])})"
    return (f"Probably {top.lower()} ({percent(body['top_prob'])}), "
            f"could also be {class_name(body['second_class']).lower()} ({percent(body['second_prob'])})")


def advice_style(advice: str) -> str:
    """Kind of advice, which picks the card colour: error, warning, info or success."""
    return STYLES.get(advice, "info")


def place_label(place: dict) -> str:
    """"Name, district, state", leaving out what the search did not give."""
    return ", ".join(part for part in (place.get("name"), place.get("admin2"), place.get("admin1")) if part)


def confidence_words(p: float) -> str:
    return "Very sure" if p >= VERY_SURE_FROM else "Fairly sure"


def result_text(body: dict) -> tuple[str, str]:
    """(title, one line of meaning) for the results card."""
    if body["decision"] == "not_a_leaf":
        return "This does not look like a potato leaf", MSG_NOT_A_LEAF
    if body["decision"] == "sure":
        return RESULTS[body["top_class"]]
    top, second = body["top_class"], body["second_class"]
    maybe = ""
    if "Other" not in (top, second):
        maybe = f"It is more likely {class_name(top).lower()}, but it could also be {class_name(second).lower()}. "
    return "Not sure", f"{maybe}Please take a closer, clearer photo."


def focus_class(body: dict) -> str:
    """The class the advice follows (same choice as the backend: late blight wins when unsure)."""
    if body["decision"] == "not_sure" and "LB" in (body["top_class"], body["second_class"]):
        return "LB"
    return body["top_class"]


def look_alike_note(body: dict) -> str | None:
    """Extra line when the result is about early or late blight."""
    if body["decision"] != "not_a_leaf" and focus_class(body) in ("EB", "LB"):
        return MSG_LOOK_ALIKE
    return None


def why_advice(body: dict) -> str:
    """The reason for the advice, in plain words."""
    focus = focus_class(body)
    if body["decision"] == "sure":
        start = {"LB": "The photo looks like late blight.", "EB": "The photo looks like early blight.",
                 "Healthy": "The leaf looks healthy, so the advice depends on the weather."}[focus]
    else:
        start = (f"The photo is not clear. To be safe, this advice treats it as possible "
                 f"{class_name(focus).lower()}." if focus != "Healthy" else
                 "The photo is not clear. The leaf may be healthy.")
    if body["weather_unavailable"]:
        return f"{start} The weather is unavailable, so this advice uses the photo only."
    risks = body["risks"]
    if focus == "EB":
        count = sum(d["wet_day"] for d in risks["days"])
        days = {0: "None of the next 3 days is", 1: "1 of the next 3 days is"}.get(
            count, f"{count} of the next 3 days are")
        end = ("Early blight likes this weather." if risks["early_blight"] == "Raised"
               else "Early blight is less likely to spread fast.")
        return f"{start} {days} wet or very humid. {end}"
    humid = [(title, d["blight_hours"]) for title, d in zip(DAY_TITLES, risks["days"]) if d["blight_day"]]
    if not humid:
        return (f"{start} None of the next 3 days has many cool, very humid hours. "
                "Late blight is less likely to spread fast.")
    listed = ", ".join(f"{hours} in the next 24 hours" if title == DAY_TITLES[0] else f"{hours} on {title.lower()}"
                       for title, hours in humid)
    end = ("Late blight spreads fast in this weather." if risks["late_blight"] == "High"
           else "This weather can help late blight spread.")
    return f"{start} Cool, very humid hours: {listed}. {end}"


def what_to_do(body: dict) -> list[str]:
    """General steps, no chemicals."""
    if body["decision"] == "not_a_leaf":
        return []
    if body["decision"] == "not_sure":
        return ["Take a closer, clearer photo in daylight and check it again.",
                "Look at the plants nearby for spots.",
                "Check again in 2-3 days."]
    if body["top_class"] == "Healthy":
        return ["Keep checking your plants every few days while the weather is humid."]
    return ["Remove badly affected leaves and destroy them away from the field.",
            "Avoid watering late in the day.",
            "Check the plants nearby.",
            "Check again in 2-3 days."]


def chip_label(disease: str, risk: str) -> str:
    return f"{disease} spread risk: {risk}"


def weather_icon(day: dict) -> str:
    """Icon for a day card, chosen from that day's forecast."""
    if day["rain_mm"] > 0:
        return "rain"
    if max(day["humid_hours"], day["blight_hours"]) >= WET_DAY_MIN_HUMID_HOURS:
        return "fog"
    return "partly" if day["humid_hours"] > 0 else "sun"


def day_cards(days: list[dict]) -> list[dict]:
    return [{"title": title,
             "good": d["blight_day"],
             "temp": temp_range(d),
             "icon": weather_icon(d),
             "wet": d["rain_mm"] > 0,
             "verdict": "Blight can spread" if d["blight_day"] else "Blight unlikely to spread",
             "rain": f"{d['rain_mm']:.1f} mm rain" if d["rain_mm"] > 0 else "No rain"}
            for title, d in zip(DAY_TITLES, days)]


def drop_duplicates(places: list[dict]) -> list[dict]:
    """Keep the first (highest ranked) of results with the same label, or the same name close together."""
    kept = []
    for place in places:
        if not any(place_label(place) == place_label(other)
                   or (place.get("name") == other.get("name")
                       and abs(place["latitude"] - other["latitude"]) <= SAME_PLACE_DEG
                       and abs(place["longitude"] - other["longitude"]) <= SAME_PLACE_DEG)
                   for other in kept):
            kept.append(place)
    return kept


def confidence_chip(body: dict) -> str | None:
    """Very sure / Fairly sure. None when not sure: the tile's heading already says so."""
    return confidence_words(body["top_prob"]) if body["decision"] == "sure" else None


def spray_text(body: dict) -> str:
    """What the "When to spray" tile says."""
    if body["spray_window"]:
        return body["spray_window"]
    if body["advice"] in SPRAY_ADVICE:  # spraying is advised but there is no forecast to pick a time from
        return "Check the weather before you spray"
    return "No spraying needed"


def parse_window(text: str | None) -> tuple[str, int, int] | None:
    """"Today 3 PM to 6 PM" -> ("Today", 15, 18). None for anything else."""
    found = re.fullmatch(r"(Today|Tomorrow) (\d{1,2}) (AM|PM) to (\d{1,2}) (AM|PM)", text or "")
    if not found:
        return None
    day, start, start_half, end, end_half = found.groups()
    hour = lambda h, half: int(h) % 12 + (12 if half == "PM" else 0)
    return day, hour(start, start_half), hour(end, end_half)


def bar_position(hour: float) -> float:
    """Per cent along the 6 AM to 6 PM bar."""
    return (hour - SPRAY_FIRST_HOUR) / (SPRAY_LAST_HOUR - SPRAY_FIRST_HOUR) * 100


def day_bar_rows(window: str | None, now_hour: float) -> list[dict]:
    """The bar for the window's day (today if there is no window). "now" is marked only on a window today."""
    parsed = parse_window(window)
    if not parsed:
        return [{"label": "Today", "span": None, "now": None}]
    day, start, end = parsed
    marked = day == "Today" and SPRAY_FIRST_HOUR <= now_hour <= SPRAY_LAST_HOUR
    return [{"label": day, "span": (bar_position(start), bar_position(end) - bar_position(start)),
             "now": bar_position(now_hour) if marked else None}]


def day_bar_note(rows: list[dict], clock: str) -> str:
    """The line under the bar: only mentions what is drawn."""
    if rows[0]["now"] is not None:
        return f"Now {clock} (orange line). Green shows the spray window."
    return "Green shows the spray window." if rows[0]["span"] else "No spray window on this bar."


def temp_range(day: dict) -> str:
    return f"{day['t_min']:.0f}\u2013{day['t_max']:.0f} \u00b0C"


# ---------------- calls ----------------
def find_places(text: str) -> tuple[list[tuple[str, dict]], str | None]:
    """(suggestions, message). A suggestion is ("Name, district, state", {"lat", "lon"}), places in India."""
    text = text.strip()
    if len(text) < MIN_SEARCH_LETTERS:
        return [], None
    try:
        reply = requests.get(GEOCODE_URL, params={"name": text, "count": 10, "language": "en", "countryCode": "IN"},
                             timeout=GEOCODE_TIMEOUT_S)
        reply.raise_for_status()
        places = reply.json().get("results") or []  # no "results" key at all when nothing matches
        found = [(place_label(p), {"lat": p["latitude"], "lon": p["longitude"]}) for p in drop_duplicates(places)]
    except (requests.RequestException, ValueError, KeyError, AttributeError, TypeError):
        return [], MSG_SEARCH_FAILED
    return found, None if found else MSG_NO_PLACE_FOUND


def call_api(method: str, path: str, **kwargs):
    try:
        reply = requests.request(method, API_URL + path, timeout=API_TIMEOUT_S, **kwargs)
        if reply.status_code == 400:
            raise ServiceError(reply.json()["detail"])
        reply.raise_for_status()
        return reply.json()
    except (requests.RequestException, ValueError, KeyError) as e:
        raise ServiceError(MSG_UNREACHABLE) from e


def check_leaf(photo: bytes, name: str, place: dict) -> dict:
    """place: {"lat", "lon"}."""
    return call_api("POST", "/predict", files={"file": (name, photo)}, data=place)


# ---------------- look ----------------
def markup(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


def section(title: str, anchor: str = "") -> None:
    markup(f'<h2 class="section" id="{anchor}">{title}</h2>')


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def hero() -> None:
    badges = "".join(f'<span class="badge">{icon(name)}{text}</span>' for name, text in (
        ("check", "Free"), ("shield", "Photo not saved"), ("chip", "Works on a phone")))
    markup('<div class="hero"><div>'
           "<h1>Is your potato leaf sick? Find out in seconds.</h1>"
           "<p>Photograph a leaf and get a clear spray decision for the next 3 days.</p>"
           '<p class="season">Winter fog and humidity bring late blight. Check your leaves this Rabi season.</p>'
           f'<div class="badges">{badges}</div>'
           '<a class="cta" href="#check" target="_self">Check your leaf</a></div>'
           f'<div><img class="shot" src="{data_uri(ASSETS / "hero.png")}" alt="A potato leaf next to a colour map of '
           'the areas that influenced the result: late blight found"></div></div>')


def how_it_works() -> None:
    section("How it works")
    cards = "".join(f'<div class="card"><span class="chip-icon">{icon(name)}</span><h3>{title}</h3><p>{line}</p></div>'
                    for name, title, line in (
                        ("camera", "Upload", "A photo of one leaf."),
                        ("search", "Check", "We look at it and the next 3 days of weather."),
                        ("check", "Act", "Clear advice and a spray window.")))
    markup(f'<div class="grid steps-line">{cards}</div>')


def box(kind: str, icon_name: str, message: str) -> None:
    markup(f'<div class="{kind}">{icon(icon_name)}<span>{html.escape(message)}</span></div>')


def error_box(message: str) -> None:
    box("errorbox", "warning", message)


def top_bar() -> None:
    markup(f'<div class="topbar"><div class="brand">{icon("leaf")}<span>BlightScan-Field</span></div>'
           '<span class="tag">AWS Winter Hacks 2026</span></div>')


# ---------------- page ----------------
def suggest_places(text: str) -> list[tuple[str, dict]]:
    """Called by the search box while the user types; keeps the message to show under it."""
    found, st.session_state.search_message = find_places(text)
    return found


def forget_search_message() -> None:
    st.session_state.search_message = None


def pick_place() -> dict | None:
    """Returns the form fields for /predict, or None while no place is chosen."""
    markup('<p class="label">Type your village, town or district</p>')
    place = st_searchbox(suggest_places,
                         placeholder="Type at least 3 letters", key="place_box", debounce=300,
                         reset_function=forget_search_message,
                         style_overrides={"searchbox": {"optionEmpty": "hidden", "control": {"minHeight": 48}}})
    if st.session_state.get("search_message"):
        box("hint", "search", st.session_state.search_message)
    elif place is None:
        box("hint", "search", MSG_PLACE_FIRST)
    return place


def pick_upload() -> tuple[tuple[bytes, str] | None, tuple[bytes, str] | None]:
    """Upload box and button. Returns (uploaded photo, photo to check now)."""
    file = st.file_uploader("Upload a clear photo of a single potato leaf.", type=["jpg", "jpeg", "png", "webp"])
    upload = None if file is None else (file.getvalue(), file.name)
    with st.expander("How to take a good photo"):
        st.markdown("\n".join(f"- {tip}" for tip in PHOTO_TIPS))
    chosen = None
    with st.container(key="check_button"):
        if st.button("Check my leaf", type="primary", width="stretch"):
            if upload is None:
                error_box("Please upload a photo first.")
            else:
                chosen = upload
    return upload, chosen


def pick_sample() -> tuple[bytes, str] | None:
    chosen = None
    markup('<p class="label">Or try a sample leaf</p>')
    with st.container(key="samples"):
        for column, (label, file_name) in zip(st.columns(len(SAMPLES)), SAMPLES):
            column.image(str(SAMPLE_DIR / file_name), width="stretch")
            if column.button(label, width="stretch"):
                chosen = (SAMPLE_DIR / file_name).read_bytes(), file_name
    return chosen


def show_preview(data: bytes | None) -> None:
    photo = None if data is None else open_preview(data)
    with st.container(key="preview"):
        if photo is None:
            markup(f'<div class="empty">{icon("camera")}<span>Your photo will appear here</span></div>')
        else:
            st.image(photo, width="stretch")


def open_preview(data: bytes) -> Image.Image | None:
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:  # noqa: BLE001 - the backend will answer with a clear message
        return None


def check_section() -> tuple[dict, Image.Image | None] | None:
    section("Check your leaf", "check")
    with st.container(key="check_card"):
        place = pick_place()
        left, right = st.columns(2, gap="large")
        with left:
            upload, chosen = pick_upload()
        chosen = pick_sample() or chosen
        with right:
            shown = chosen or upload
            show_preview(None if shown is None else shown[0])
        if chosen is None:
            return None
        if place is None:
            box("hint", "search", "Please choose your place first.")
            return None
        data, name = chosen
        progress = st.empty()
        progress.markdown('<div class="progress"><span>Checking leaf</span><b>\u2192</b><span>Reading weather</span>'
                          '<b>\u2192</b><span>Preparing advice</span></div>', unsafe_allow_html=True)
        try:
            body = check_leaf(data, name, place)
        except ServiceError as e:
            progress.empty()
            error_box(str(e))
            return None
        progress.empty()
        st.success("Done. Your result is below.")
    return body, open_preview(data)


def tile(label: str, icon_name: str, inner: str, kind: str = "") -> str:
    return f'<div class="tile {kind}"><span class="tile-label">{icon(icon_name)}{label}</span>{inner}</div>'


def show_tiles(body: dict) -> None:
    title, meaning = result_text(body)
    sure = confidence_chip(body)
    chip = f'<span class="pill">{sure}</span>' if sure else ""
    spray = spray_text(body)
    size = "big small" if len(spray) > 24 else "big"
    markup('<div class="grid">'
           + tile("Diagnosis", "leaf", f'<span class="big">{title}</span><p>{meaning}</p>{chip}')
           + tile("What to do", "shield", f'<span class="big">{html.escape(body["advice"])}</span>',
                  advice_style(body["advice"]))
           + tile("When to spray", "clock", f'<span class="{size}">{html.escape(spray)}</span>')
           + "</div>")


def show_day_bar(window: str | None) -> None:
    now = now_ist()
    day_rows = day_bar_rows(window, now.hour + now.minute / 60)
    rows = ""
    for row in day_rows:
        fill = marker = ""
        if row["span"]:
            fill = f'<div class="window-fill" style="left:{row["span"][0]:.1f}%;width:{row["span"][1]:.1f}%"></div>'
        if row["now"] is not None:
            marker = f'<div class="now" style="left:{row["now"]:.1f}%"></div>'
        rows += f'<div class="dayrow"><span>{row["label"]}</span><div class="track">{fill}{marker}</div></div>'
    clock = now.strftime("%I:%M %p").lstrip("0")
    markup(f'<div class="daybar">{rows}<div class="scale"><span>6 AM</span><span>12 PM</span><span>6 PM</span></div>'
           f'<p class="daybar-note">{day_bar_note(day_rows, clock)}</p></div>')


def show_photos(body: dict, photo: Image.Image | None) -> None:
    if body["decision"] != "sure" or not body["heatmap_png_base64"]:
        return
    with st.container(key="photos"):
        left, right = st.columns(2, gap="medium")
        if photo is not None:
            left.image(photo, width="stretch")
        right.image(base64.b64decode(body["heatmap_png_base64"]), width="stretch")
        st.caption("Areas that influenced the result. They may show where the disease is. An aid, not proof.")


def show_reason(body: dict) -> None:
    markup(f'<div class="why {advice_style(body["advice"])}">{html.escape(body["reason"])}</div>')
    if look_alike_note(body):
        box("hint", "warning", look_alike_note(body))
    with st.expander("Why this advice?"):
        st.write(why_advice(body))
    section("What to do now")
    steps = "".join(f"<li>{icon('check')}<span>{step}</span></li>" for step in what_to_do(body))
    markup(f'<div class="todo"><ul>{steps}</ul></div>')


def show_weather(body: dict) -> None:
    section("Weather")
    if body["weather_unavailable"]:
        box("hint", "cloud", MSG_NO_WEATHER)
        return
    risks = body["risks"]
    cards = "".join(
        f'<div class="card {"can-spread" if d["good"] else "unlikely"}">'
        f'<span class="chip-icon tone-{d["icon"]}">{icon(d["icon"])}</span>'
        f'<h3>{d["title"]}</h3><p class="temp">{d["temp"]}</p>'
        f'<p class="verdict{" spread" if d["good"] else ""}">{d["verdict"]}</p>'
        f'<p class="rain{"" if d["wet"] else " dry"}">{icon("drop")}{d["rain"]}</p></div>'
        for d in day_cards(risks["days"]))
    chips = "".join(f'<span class="chip {CHIP_COLOURS[risks[key]]}">{chip_label(label, risks[key])}</span>'
                    for key, label in (("late_blight", "Late blight"), ("early_blight", "Early blight")))
    markup(f'<div class="grid weather">{cards}</div><p class="note">Based on cool, very humid hours in the forecast.</p>'
           f'<div class="chips">{chips}</div>'
           '<p class="note">How much the next 3 days of weather favour each disease.</p>')


def show_result(body: dict, photo: Image.Image | None) -> None:
    section("Your result")
    if body["decision"] == "not_a_leaf":
        title, meaning = result_text(body)
        box("hint", "leaf", f"{title}. {meaning}")
        return
    show_tiles(body)
    show_day_bar(body["spray_window"])
    show_photos(body, photo)
    show_reason(body)
    show_weather(body)


def accuracy_section() -> None:
    tiles = "".join(f'<div class="tile">{body}</div>' for body in (
        '<span class="stat">2,718</span><p>test photos it had never seen</p>',
        '<span class="stat">95%</span><p>correct</p>',
        '<p>Trained on photos from</p><span class="stat">Uttar Pradesh</span>'))
    markup('<div class="band soft"><h2 class="section">How accurate is it?</h2>'
           f'<div class="grid">{tiles}</div>'
           '<p class="weakness">Main weakness: early and late blight can look alike.</p></div>')


def node(icon_name: str, text: str) -> str:
    return f'<div class="node">{icon(icon_name)}<span>{text}</span></div>'


def under_the_hood() -> None:
    arrow = '<span class="arrow">&rarr;</span>'
    photo_lane = arrow.join((node("camera", "Your photo"), node("chip", "ResNet-18 model (fine-tuned)"),
                             node("search", "Grad-CAM heatmap")))
    weather_lane = arrow.join((node("cloud", "Open-Meteo 3-day forecast"), node("drop", "Blight weather rule")))
    markup('<div class="band neutral"><h2 class="section">Under the hood</h2>'
           f'<div class="flow"><div class="lanes"><div class="lane">{photo_lane}</div>'
           f'<div class="lane">{weather_lane}</div></div>'
           f'<div class="final">{arrow}{node("check", "Advice")}</div></div>'
           '<p class="note">Runs on AWS (EC2, S3)</p></div>')


def footer(body: dict) -> None:
    lines = (body.get("safety_note", SAFETY_NOTE), body.get("disclaimer", DISCLAIMER), "Your photo is not saved.",
             "Leaf images: PLDD, CC BY 4.0", "Built for AWS Winter Hacks 2026")
    markup('<div class="site-footer">' + "".join(f"<p>{html.escape(line)}</p>" for line in lines) + "</div>")


def main() -> None:
    st.set_page_config(page_title="BlightScan-Field", page_icon=str(ASSETS / "favicon.png"), layout="wide")
    markup(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>")
    top_bar()
    hero()
    how_it_works()
    result = check_section()
    body = {}
    if result is not None:
        body, photo = result
        show_result(body, photo)
    accuracy_section()
    under_the_hood()
    footer(body)


if __name__ == "__main__":
    main()
