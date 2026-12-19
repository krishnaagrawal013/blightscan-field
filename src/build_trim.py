"""Build data/resized_trim/ from the ORIGINAL photos: trim black bars, then resize.

  python -m src.build_trim --test 200 --out <dir> --log <csv>   # random sample, separate output folder
  python -m src.build_trim --full                               # all images in data/splits.csv

Shorter side -> 256, aspect kept, never upscaled, JPEG quality 90, same file names as data/resized/.
"""
import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageOps

from src.data import ROOT, SEED, read_splits
from src.trim import trim_black_bars

TARGET = 256
LOG_FIELDS = ["image_path", "split", "class", "orig_w", "orig_h", "top", "bottom", "left", "right",
              "share_removed", "trimmed", "fell_back", "reason", "out_w", "out_h"]


def process(args):
    row, out_dir = args
    rel = row["image_path"]
    src = ROOT / rel
    dst = Path(out_dir) / rel[len("data/pldd_up/"):]
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    ow, oh = im.size
    im, info = trim_black_bars(im)
    w, h = im.size
    s = TARGET / min(w, h)
    if s < 1:  # never upscale
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    im.save(dst, "JPEG", quality=90)
    return {"image_path": rel, "split": row["split"], "class": row["class"], "orig_w": ow, "orig_h": oh,
            "top": info["top"], "bottom": info["bottom"], "left": info["left"], "right": info["right"],
            "share_removed": round(info["share_removed"], 4), "trimmed": int(info["trimmed"]),
            "fell_back": int(info["fell_back"]), "reason": info["reason"],
            "out_w": im.size[0], "out_h": im.size[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0, help="process N random images only")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "resized_trim"))
    ap.add_argument("--log", default=str(ROOT / "data" / "trim_log.csv"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    assert a.test or a.full, "give --test N or --full"
    rows = [r for r in read_splits() if r["class"] != "Other"]  # trimming is for the leaf photos only
    if a.test:
        rows = random.Random(SEED).sample(rows, a.test)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        res = p.map(process, [(r, a.out) for r in rows], chunksize=16)
    with open(a.log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(res)
    print(f"done: {len(res)} images -> {a.out}; log -> {a.log}")


if __name__ == "__main__":
    main()
