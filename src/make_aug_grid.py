"""Save a 4x4 grid of augmented TRAIN images (with labels) to data/review/aug_grid.jpg."""
import random

import torch
from PIL import Image, ImageDraw

from src.data import (CLASSES, ROOT, BlightDataset, build_transform, seed_everything)

seed_everything()
ds = BlightDataset("train", transform=build_transform(train=True))  # no normalisation: images stay viewable
idx = random.Random(42).sample(range(len(ds)), 16)
tile, bar = 224, 22
sheet = Image.new("RGB", (4 * tile, 4 * (tile + bar)), "white")
d = ImageDraw.Draw(sheet)
for k, i in enumerate(idx):
    x, y = ds[i]
    img = Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8"))
    cx, cy = (k % 4) * tile, (k // 4) * (tile + bar)
    sheet.paste(img, (cx, cy + bar))
    d.text((cx + 4, cy + 5), f"{CLASSES[y]}  [{ds.rows[i]['split']}]", fill="black")
out = ROOT / "data" / "review" / "aug_grid.jpg"
sheet.save(out, quality=90)
print("saved", out)
