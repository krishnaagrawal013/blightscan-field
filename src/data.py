"""Dataset, transforms and DataLoaders for BlightScan-Field.

splits.csv columns: image_path, class, cluster_id, split
image_path points at data/pldd_up/...; we load the same file name from data/resized_trim/.
Train: random crop + augmentation. Val/test: fixed crops (1, or 3 for wide photos).
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

SEED = 42
# THE single list of classes. Order = label number 0..3. "Other" (not a potato leaf) was added last, so
# EB/Healthy/LB keep their old numbers. Everything else imports this list.
CLASSES = ["EB", "Healthy", "LB", "Other"]
DISEASE_LABELS = [0, 1, 2]         # the real potato-leaf classes
OTHER_LABEL = CLASSES.index("Other")
# image_path in splits.csv starts with one of these; the rest of the path is the same in the image folder
SOURCE_PREFIXES = ("data/pldd_up/", "data/other_raw/")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
CROP = 224
WIDE_RATIO = 1.5                   # long side / short side above this -> 3 crops in "multi" mode
EVAL_MODES = ("multi", "centre")

ROOT = Path(__file__).resolve().parents[1]
SPLITS_CSV = ROOT / "data" / "splits.csv"
RESIZED_DIR = ROOT / "data" / "resized"            # plain resize (kept, untouched)
DEFAULT_IMAGE_DIR = ROOT / "data" / "resized_trim"  # black bars trimmed, then resized (default)
NORM_JSON = ROOT / "data" / "norm_stats.json"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resized_path(image_path: str, image_dir=DEFAULT_IMAGE_DIR) -> Path:
    """data/pldd_up/EB/x.jpg -> <image_dir>/EB/x.jpg ; data/other_raw/Other/y.jpg -> <image_dir>/Other/y.jpg"""
    rel = image_path.replace("\\", "/")
    for prefix in SOURCE_PREFIXES:
        if rel.startswith(prefix):
            return Path(image_dir) / rel[len(prefix):]
    raise ValueError(f"unknown image path: {image_path}")


def read_splits(split: str | None = None):
    """Return a list of dict rows (optionally only one split)."""
    with open(SPLITS_CSV, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


def stratified_sample(rows, limit: int):
    """`limit` rows taken class by class in turn, so even a tiny sample contains every class."""
    rng = random.Random(SEED)
    by_class = [[r for r in rows if r["class"] == c] for c in CLASSES]
    for group in by_class:
        rng.shuffle(group)
    out = []
    while len(out) < limit and any(by_class):
        for group in by_class:
            if group and len(out) < limit:
                out.append(group.pop())
    return out


class EnsureMinSide:
    """Upscale only if the shorter side is below `size`, so a 224 crop always fits.
    (A few resized images are smaller than 224. Most are already >= 224.)"""

    def __init__(self, size: int = CROP):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = min(w, h)
        if m >= self.size:
            return img
        s = self.size / m
        return img.resize((max(self.size, round(w * s)), max(self.size, round(h * s))), Image.BICUBIC)


def _dir_name(image_dir) -> str:
    return Path(image_dir).name


def load_norm_stats(image_dir=DEFAULT_IMAGE_DIR):
    """mean/std from data/norm_stats.json. Refuses stats made for a different image folder or class list."""
    with open(NORM_JSON) as fh:
        d = json.load(fh)
    if d.get("classes") != CLASSES:
        raise ValueError(
            f"norm_stats.json was computed for classes {d.get('classes')}, not {CLASSES}. "
            "Re-run compute_norm_stats()."
        )
    if d.get("image_dir") != _dir_name(image_dir):
        raise ValueError(
            f"norm_stats.json was computed for '{d.get('image_dir')}', not '{_dir_name(image_dir)}'. "
            "Re-run compute_norm_stats(image_dir=...)."
        )
    return d["mean"], d["std"]


NORMS = ("dataset", "imagenet")
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_norm(norm: str = "dataset", image_dir=DEFAULT_IMAGE_DIR):
    """(mean, std) for NORMALISATION.
    "dataset":  measured on our own train photos (norm_stats.json). For SmallCNN, which starts from scratch.
    "imagenet": the numbers ImageNet-pretrained weights were trained with. A fine-tuned model should see
                inputs on the same scale as during pre-training."""
    if norm == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if norm == "dataset":
        return load_norm_stats(image_dir)
    raise ValueError(f"unknown norm '{norm}', choose from {NORMS}")


def build_transform(train: bool, mean=None, std=None):
    """Train: rotate a bit, random 224 crop, flips, MILD colour jitter (no hue shift).
    train=False: centre crop 224 only (used for the stats pass; val/test loaders use EvalCrops).
    mean/std=None -> no normalisation."""
    if train:
        steps = [
            EnsureMinSide(CROP),
            T.RandomRotation(10),  # small rotation, before the crop
            T.RandomCrop(CROP),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            # mild: colour is a disease clue, so no hue change
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.0),
        ]
    else:
        steps = [EnsureMinSide(CROP), T.CenterCrop(CROP)]
    steps.append(T.ToTensor())
    if mean is not None:
        steps.append(T.Normalize(mean, std))
    return T.Compose(steps)


class EvalCrops:
    """Val/test transform. Returns a stack of crops, shape (k, 3, 224, 224).

    MULTI-CROP: a CNN only sees the pixels inside its crop. On a wide photo the single centre crop
    misses both ends of the long side, where the disease may be. So for aspect ratio > 1.5 we look
    3 times (start, centre, end of the long side) and average the answers later. Other photos, and
    mode="centre", get just the centre crop (k = 1). No randomness, no augmentation.
    """

    def __init__(self, mode: str = "multi", mean=None, std=None):
        assert mode in EVAL_MODES, mode
        self.mode = mode
        self.fit = EnsureMinSide(CROP)
        steps = [T.ToTensor()]
        if mean is not None:
            steps.append(T.Normalize(mean, std))
        self.to_tensor = T.Compose(steps)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = self.fit(img)
        w, h = img.size
        centre = TF.center_crop(img, CROP)  # identical to the old centre-crop-only mode
        crops = [centre]
        if self.mode == "multi" and max(w, h) / min(w, h) > WIDE_RATIO:
            mid_top, mid_left = int(round((h - CROP) / 2.0)), int(round((w - CROP) / 2.0))
            if w > h:  # long side is the width: left, centre, right
                crops = [TF.crop(img, mid_top, 0, CROP, CROP), centre, TF.crop(img, mid_top, w - CROP, CROP, CROP)]
            else:      # long side is the height: top, centre, bottom
                crops = [TF.crop(img, 0, mid_left, CROP, CROP), centre, TF.crop(img, h - CROP, mid_left, CROP, CROP)]
        return torch.stack([self.to_tensor(c) for c in crops])


def collate_crops(batch):
    """Images have 1 or 3 crops, so they cannot be stacked per image. Instead put ALL crops into one
    big batch and remember which image each came from.
    Returns (crops (N,3,224,224), labels (B,), owner (N,) = image index 0..B-1 of every crop)."""
    crops = torch.cat([c for c, _ in batch])
    labels = torch.tensor([y for _, y in batch])
    owner = torch.cat([torch.full((len(c),), i, dtype=torch.long) for i, (c, _) in enumerate(batch)])
    return crops, labels, owner


class BlightDataset(Dataset):
    def __init__(self, split: str, transform=None, limit: int | None = None, image_dir=DEFAULT_IMAGE_DIR):
        self.image_dir = Path(image_dir)
        rows = read_splits(split)
        if limit is not None and limit < len(rows):
            rows = stratified_sample(rows, limit)  # tiny subset for smoke tests only
        self.rows = rows
        self.transform = transform
        self.labels = [CLASS_TO_IDX[r["class"]] for r in rows]
        self.clusters = [r["cluster_id"] for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(resized_path(r["image_path"], self.image_dir)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def compute_norm_stats(batch_size: int = 128, num_workers: int = 0, limit: int | None = None, save: bool = True,
                       image_dir=DEFAULT_IMAGE_DIR):
    """Per-channel mean/std over the TRAIN split only (centre crop, no augmentation)."""
    ds = BlightDataset("train", transform=build_transform(train=False), limit=limit, image_dir=image_dir)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    n = 0
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    for x, _ in dl:
        x = x.double()
        n += x.shape[0] * x.shape[2] * x.shape[3]
        s += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))
    mean = s / n
    std = (s2 / n - mean ** 2).sqrt()
    stats = {"mean": mean.tolist(), "std": std.tolist(), "n_images": len(ds), "split": "train",
             "image_dir": _dir_name(image_dir), "classes": CLASSES}
    if save:
        with open(NORM_JSON, "w") as fh:
            json.dump(stats, fh, indent=2)
    return stats


def _worker_init(worker_id: int):
    s = SEED + worker_id
    np.random.seed(s)
    random.seed(s)


def make_loader(split: str, batch_size: int = 32, num_workers: int = 0, limit: int | None = None,
                image_dir=DEFAULT_IMAGE_DIR, eval_mode: str = "multi", norm: str = "dataset"):
    """DataLoader for 'train' | 'val' | 'test'. norm: see get_norm ("dataset" needs norm_stats.json).

    train batches: (images, labels). eval_mode is ignored.
    val/test batches: (crops, labels, owner), see collate_crops. eval_mode "multi" or "centre"."""
    mean, std = get_norm(norm, image_dir)
    train = split == "train"
    transform = build_transform(True, mean, std) if train else EvalCrops(eval_mode, mean, std)
    ds = BlightDataset(split, transform=transform, limit=limit, image_dir=image_dir)
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        generator=g,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        drop_last=False,
        collate_fn=None if train else collate_crops,
    )


if __name__ == "__main__":
    import sys

    seed_everything()
    d = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE_DIR  # e.g. python -m src.data data/resized
    print(compute_norm_stats(image_dir=d))
