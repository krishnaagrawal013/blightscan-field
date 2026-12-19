"""Grad-CAM (Selvaraju et al. 2017): which parts of the photo pushed the model towards a class?

    python -m src.gradcam        # builds results/gradcam_right.jpg and gradcam_wrong.jpg (VAL leaf photos only)

From Python:
    model = predict.load_model()
    heat = gradcam(model, input_tensor(pil_image))     # 224x224, values 0..1
    picture = overlay(pil_image, heat)

The heatmap explains ONE 224x224 crop. For very wide photos that is the centre crop only, although
predict_image averages 3 crops.
"""
import csv
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src import predict  # same loaded model and same preprocessing as the app
from src.data import CLASSES, CROP, ROOT, SEED, EnsureMinSide, read_splits, resized_path

ALPHA = 0.4  # opacity of the heatmap in overlay()


def input_tensor(pil_image: Image.Image) -> torch.Tensor:
    """(1, 3, 224, 224): predict.py's preprocessing, centre crop."""
    predict.load_model()
    crops = predict._transform(predict.prepare(pil_image))  # 1 crop, or 3 with the centre one in the middle
    return crops[len(crops) // 2].unsqueeze(0)


def gradcam(model, input_tensor: torch.Tensor, class_index: int | None = None) -> np.ndarray:
    """Heatmap (224, 224), float32 in 0..1, for one image tensor (1, 3, 224, 224).
    class_index None = the predicted class. The model is left as it was (eval/train mode, gradients)."""
    assert input_tensor.ndim == 4 and len(input_tensor) == 1, input_tensor.shape
    was_training = model.training
    model.eval()  # batch norm and dropout behave as at prediction time
    saved = []
    hook = model.layer4.register_forward_hook(lambda module, inputs, output: saved.append(output))
    try:
        # The gradient trap: with frozen weights (or inside torch.no_grad) nothing would record gradients.
        # Turning grad on here and asking for it on a copy of the INPUT works in both cases.
        with torch.enable_grad():
            x = input_tensor.detach().clone().requires_grad_(True)
            logits = model(x)
            if class_index is None:
                class_index = int(logits.argmax(1))
            maps = saved[0]                                              # (1, 512, 7, 7)
            # autograd.grad returns just this gradient and leaves the weights' .grad untouched
            grads = torch.autograd.grad(logits[0, class_index], maps)[0]
    finally:
        hook.remove()
        model.train(was_training)
    weights = grads.mean(dim=(2, 3), keepdim=True)                       # importance of each map
    cam = F.relu((weights * maps.detach()).sum(dim=1, keepdim=True))     # keep what speaks FOR the class
    cam = F.interpolate(cam, size=(CROP, CROP), mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.numpy().astype(np.float32)


def jet(values: np.ndarray) -> np.ndarray:
    """0..1 -> RGB 0..255: blue (low), green, yellow, red (high)."""
    return np.stack([np.clip(1.5 - np.abs(4 * values - k), 0, 1) for k in (3, 2, 1)], axis=-1) * 255


def overlay(pil_image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """The photo as the model saw it (rotated upright, shrunk) with the heatmap over the centre crop.
    On a wide photo the parts outside the crop stay uncoloured: the heatmap says nothing about them."""
    img = EnsureMinSide(CROP)(predict.prepare(pil_image))
    w, h = img.size
    top, left = int(round((h - CROP) / 2.0)), int(round((w - CROP) / 2.0))  # as torchvision's center_crop
    out = np.asarray(img, dtype=np.float32).copy()
    region = out[top:top + CROP, left:left + CROP]
    region[:] = (1 - ALPHA) * region + ALPHA * jet(heatmap)
    return Image.fromarray(out.round().astype(np.uint8))


# ---------------- grids from validation ----------------
def val_leaf_predictions():
    """Rows of results/val_probs.csv for the leaf classes only (Other photos show people: left out)."""
    clusters = {r["image_path"]: r["cluster_id"] for r in read_splits("val")}
    with open(predict.VAL_PROBS_CSV, newline="") as fh:
        rows = []
        for r in csv.DictReader(fh):
            if r["true_class"] == "Other":
                continue
            probs = [float(r[f"p_{c}"]) for c in CLASSES]
            k = int(np.argmax(probs))
            rows.append({"path": r["image_path"], "true": r["true_class"], "pred": CLASSES[k], "prob": probs[k],
                         "cluster": clusters[r["image_path"]]})
    return rows


def take(rows, n, rng, used_clusters):
    """n random rows, at most one per cluster (the dataset has many flipped/rotated copies of one photo)."""
    rows = list(rows)
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(out) < n and r["cluster"] not in used_clusters:
            used_clusters.add(r["cluster"])
            out.append(r)
    return out


def choose(rows):
    rng, used = random.Random(SEED), set()
    right = [r for c in ("EB", "Healthy", "LB")
             for r in take([x for x in rows if x["true"] == c == x["pred"]], 4, rng, used)]
    errors = [r for r in rows if r["true"] != r["pred"]]
    healthy = take([r for r in errors if r["true"] == "Healthy"], 4, rng, used)
    left = 12 - len(healthy)
    wrong = take([r for r in errors if (r["true"], r["pred"]) == ("EB", "LB")], (left + 1) // 2, rng, used)
    wrong += take([r for r in errors if (r["true"], r["pred"]) == ("LB", "EB")], left - len(wrong), rng, used)
    return right, wrong + healthy


def make_grid(model, rows, out_path, cell=320, caption=44):
    sheet = Image.new("RGB", (4 * cell, 3 * (cell + caption)), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=16)
    for n, r in enumerate(rows):
        with Image.open(resized_path(r["path"])) as photo:
            x = input_tensor(photo)
            # explain the class that was actually answered (multi-crop), so picture and caption agree
            picture = overlay(photo, gradcam(model, x, CLASSES.index(r["pred"])))
        wide = max(picture.size) / min(picture.size) > 1.5
        picture.thumbnail((cell - 8, cell - 8))
        cx, cy = (n % 4) * cell, (n // 4) * (cell + caption)
        sheet.paste(picture, (cx + (cell - picture.width) // 2, cy + (cell - picture.height) // 2))
        draw.text((cx + 8, cy + cell), f"true {r['true']}   predicted {r['pred']}   p={r['prob']:.2f}", "black", font)
        if wide:
            draw.text((cx + 8, cy + cell + 20), "wide photo: heatmap = centre crop", "gray", font)
    sheet.save(out_path, quality=92)


def main():
    model = predict.load_model()
    right, wrong = choose(val_leaf_predictions())
    for name, rows in (("right", right), ("wrong", wrong)):
        path = ROOT / "results" / f"gradcam_{name}.jpg"
        make_grid(model, rows, path)
        pairs = {}
        for r in rows:
            pairs[f"{r['true']}->{r['pred']}"] = pairs.get(f"{r['true']}->{r['pred']}", 0) + 1
        print(f"{path}  ({len(rows)} photos: {pairs})")


if __name__ == "__main__":
    main()
