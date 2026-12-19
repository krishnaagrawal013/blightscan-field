"""One photo in, the model's answer out. For the web app. CPU only.

    from src.predict import load_model, predict_image
    load_model()                      # once, at app start-up
    result = predict_image(pil_image) # for every photo

Choosing the thresholds (VALIDATION split only, this file never reads the test split):
    python -m src.predict --val       # run the model on all val photos -> results/val_probs.csv, print the table
    python -m src.predict --table     # print the table again from that file (a few seconds)
"""
import argparse
import csv
import io
import json

import torch
from PIL import Image, ImageOps

from src.build_trim import TARGET  # 256: shorter side of the copies the model was trained and scored on
from src.data import (CLASSES, ROOT, BlightDataset, EvalCrops, collate_crops, get_norm, make_loader,
                      read_splits)
from src.eval import predict_images  # the same crop-averaging function train and score use
from src.model import build_resnet18

# ---------------- config ----------------
MODEL_DIR = ROOT / "models" / "resnet18_ft_layer4"
# "not sure" rule, chosen on VALIDATION (see NOTES.md for the table). Change them here.
T1 = 0.70  # not sure if the top probability is below this
T2 = 0.50  # not sure if top minus second is below this (only when the top class is not Other)
# Why: on val this answers 91.6% of photos at 97.1% accuracy (no rule: 100% at 95.0%). It is about the most
# photos answered while staying at or above 97%. T2 only matters when it is larger than 2*T1 - 1 (= 0.40).
# ----------------------------------------

NOT_SURE = "not sure"
OTHER = "Other"
VAL_PROBS_CSV = ROOT / "results" / "val_probs.csv"

_model = None
_transform = None


def load_model():
    """Load the weights once (later calls return the same model). Call at app start-up."""
    global _model, _transform
    if _model is None:
        with open(MODEL_DIR / "classes.json") as fh:
            classes = json.load(fh)
        ckpt = torch.load(MODEL_DIR / "resnet18_ft_best.pt", map_location="cpu", weights_only=True)
        if not (classes == list(ckpt["classes"]) == CLASSES):
            raise ValueError(f"class order differs: {classes} / {ckpt['classes']} / {CLASSES}")
        if ckpt["arch"] != "resnet18":
            raise ValueError(f"expected a resnet18 checkpoint, got {ckpt['arch']}")
        model = build_resnet18(len(CLASSES), pretrained=False)  # no download: our weights follow
        model.load_state_dict(ckpt["state_dict"])
        _transform = EvalCrops("multi", *get_norm(ckpt["norm_name"]))  # centre crop, or 3 if aspect > 1.5
        _model = model.eval()
    return _model


def prepare(pil_image: Image.Image) -> Image.Image:
    """What happened to every training/val photo BEFORE data.py saw it (see build_trim.process):
    phone rotation fixed, RGB, shorter side shrunk to 256 (never enlarged here), saved as JPEG quality 90.
    The JPEG step matters: without it some borderline photos get a different answer. It is only done when we
    shrink, so a photo that is already a stored 256 px copy is not compressed a second time.
    Black-bar trimming is NOT done: the pipeline trimmed once when building the image folder, not at load time."""
    img = ImageOps.exif_transpose(pil_image).convert("RGB")
    w, h = img.size
    s = TARGET / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        img = Image.open(buf).convert("RGB")
    return img


def is_not_sure(top_class: str, top_prob: float, second_prob: float, t1: float = T1, t2: float = T2) -> bool:
    return top_prob < t1 or (top_class != OTHER and top_prob - second_prob < t2)


def predict_image(pil_image: Image.Image) -> dict:
    """{"probs": {class: float}, "top_class", "top_prob", "second_class", "second_prob", "answer"}.
    "answer" is the class name, or "not sure". The app should show "answer"."""
    model = load_model()
    crops = _transform(prepare(pil_image))  # (1 or 3, 3, 224, 224)
    # a "batch" of one image, so predict_images does the softmax and the average over crops
    out = predict_images(model, [collate_crops([(crops, 0)])], "cpu")
    probs = {c: float(p) for c, p in zip(CLASSES, out["probs"][0])}
    (top, top_p), (second, second_p) = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
    return {"probs": probs, "top_class": top, "top_prob": top_p, "second_class": second, "second_prob": second_p,
            "answer": NOT_SURE if is_not_sure(top, top_p, second_p) else top}


# ---------------- choosing T1 / T2 on validation ----------------
def save_val_probs(num_workers: int = 0) -> None:
    model = load_model()
    loader = make_loader("val", 32, num_workers, eval_mode="multi", norm="imagenet")
    out = predict_images(model, loader, "cpu")
    rows = read_splits("val")  # same order as the loader (not shuffled)
    assert [CLASSES.index(r["class"]) for r in rows] == out["y_true"].tolist()
    VAL_PROBS_CSV.parent.mkdir(exist_ok=True)
    with open(VAL_PROBS_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "true_class"] + [f"p_{c}" for c in CLASSES] + ["n_crops"])
        for r, p, k in zip(rows, out["probs"], out["n_crops"]):
            w.writerow([r["image_path"], r["class"]] + [f"{v:.6f}" for v in p] + [int(k)])
    print(f"saved {len(rows)} rows to {VAL_PROBS_CSV}")


def table_row(rows, t1: float, t2: float) -> dict:
    """rows: (true class, {class: prob}). Accuracy and mix-ups are counted on answered photos only."""
    answered = []
    for true, probs in rows:
        (top, p1), (_, p2) = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
        if not is_not_sure(top, p1, p2, t1, t2):
            answered.append((true, top))
    return {"t1": t1, "t2": t2, "answered": len(answered) / len(rows),
            "accuracy": sum(t == p for t, p in answered) / max(len(answered), 1),
            "eb_lb": sum({t, p} == {"EB", "LB"} for t, p in answered)}


def print_table(pairs=((0.0, 0.0), (0.5, 0.0), (0.6, 0.2), (0.7, 0.2), (T1, T2), (0.8, 0.2), (0.9, 0.2),
                       (0.95, 0.2))) -> None:
    with open(VAL_PROBS_CSV, newline="") as fh:
        rows = [(r["true_class"], {c: float(r[f"p_{c}"]) for c in CLASSES}) for r in csv.DictReader(fh)]
    print(f"validation photos: {len(rows)}")
    print("   T1    T2   answered   accuracy of answered   EB/LB mix-ups among answered")
    for t1, t2 in pairs:
        r = table_row(rows, t1, t2)
        print(f"{t1:5.2f} {t2:5.2f}   {r['answered']:7.1%}   {r['accuracy']:12.1%}   {r['eb_lb']:18d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true", help="run the model on the val split, save probs, print the table")
    ap.add_argument("--table", action="store_true", help="print the table from the saved probs")
    a = ap.parse_args()
    if a.val:
        save_val_probs()
    if a.val or a.table:
        print_table()
    else:
        ap.print_help()
