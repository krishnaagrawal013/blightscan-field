"""Remove black padding bars that touch the image edges.

A row/column counts as bar only if it is contiguous from the edge and >= 99% of its pixels are
near-black (all channels < 12). Bars are never looked for inside the picture.
"""
import numpy as np
from PIL import Image

BLACK_MAX = 12        # a pixel is near-black if all channels are below this
BAR_FRACTION = 0.99   # a row/column is bar if at least this share of its pixels is near-black
MAX_REMOVED = 0.70    # never remove more than this share of either dimension
MIN_SHORT_SIDE = 100  # if the trimmed shorter side is below this px, keep the original


def _edge_run(flags: np.ndarray) -> int:
    """Number of leading True values (contiguous from the start)."""
    if flags.all():
        return len(flags)
    return int(np.argmin(flags))


def trim_black_bars(img: Image.Image):
    """Return (image, info). info keys: top, bottom, left, right (px removed), share_removed
    (share of pixels removed), trimmed (bool), fell_back (bool), reason (str)."""
    img = img.convert("RGB")
    a = np.asarray(img)
    h, w = a.shape[:2]
    dark = a.max(axis=2) < BLACK_MAX
    row_bar = dark.mean(axis=1) >= BAR_FRACTION
    col_bar = dark.mean(axis=0) >= BAR_FRACTION
    top, bottom = _edge_run(row_bar), _edge_run(row_bar[::-1])
    left, right = _edge_run(col_bar), _edge_run(col_bar[::-1])
    info = dict(top=top, bottom=bottom, left=left, right=right, share_removed=0.0,
                trimmed=False, fell_back=False, reason="", orig_size=(w, h), new_size=(w, h))
    if top + bottom + left + right == 0:
        info["reason"] = "no bars"
        return img, info
    nh, nw = h - top - bottom, w - left - right
    if nh <= 0 or nw <= 0 or (top + bottom) / h > MAX_REMOVED or (left + right) / w > MAX_REMOVED:
        # removing this much is not a bar, it is (nearly) a black image: keep the original
        info.update(fell_back=True, reason="would remove >70% of a dimension")
        return img, info
    if min(nh, nw) < MIN_SHORT_SIDE:
        info.update(fell_back=True, reason=f"shorter side would be {min(nh, nw)}px (<{MIN_SHORT_SIDE})")
        return img, info
    out = img.crop((left, top, w - right, h - bottom))
    info.update(trimmed=True, share_removed=1 - (nh * nw) / (h * w), reason="trimmed", new_size=(nw, nh))
    return out, info
