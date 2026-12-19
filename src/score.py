"""Score a saved checkpoint on one split, with centre-crop AND multi-crop, side by side.

  python -m src.score --ckpt models/smallcnn_best.pt                # val (default)
  python -m src.score --ckpt models/smallcnn_best.pt --split test   # test: only when asked explicitly

Works for both models: the checkpoint says which architecture and normalisation it needs (--arch and
--norm are optional; giving one that contradicts the checkpoint is an error).

Use the test split once, at the very end. If you pick models or settings by looking at test scores,
the test score stops being an honest estimate of how the model does on new photos.
"""
import argparse

import numpy as np
import torch

from src.data import CLASSES, DEFAULT_IMAGE_DIR, EVAL_MODES, NORMS, SEED, get_norm, make_loader, seed_everything
from src.eval import evaluate, predict_images, print_report
from src.model import ARCHS, SmallCNN, build_resnet18

DEFAULT_NORM = {"smallcnn": "dataset", "resnet18": "imagenet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data-dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="use only N images (smoke tests)")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--arch", choices=ARCHS, default=None, help="default: what the checkpoint says")
    ap.add_argument("--norm", choices=NORMS, default=None, help="default: what the checkpoint says")
    a = ap.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.ckpt, map_location=device)
    assert list(ckpt["classes"]) == CLASSES, f"class order differs: {ckpt['classes']}"
    # SmallCNN checkpoints (train.py) have no "arch"/"norm_name" entry, hence the fallbacks
    arch = ckpt.get("arch", "smallcnn")
    if a.arch and a.arch != arch:
        raise ValueError(f"checkpoint is a {arch}, not a {a.arch}")
    norm = ckpt.get("norm_name", DEFAULT_NORM[arch])
    if a.norm and a.norm != norm:
        raise ValueError(f"checkpoint was trained with --norm {norm}, not {a.norm}")
    model = build_resnet18(len(CLASSES), pretrained=False) if arch == "resnet18" else SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

    # the photos must be normalised exactly as they were in training
    if not np.allclose(np.array(ckpt["norm"]), np.array(get_norm(norm, a.data_dir)), atol=1e-4):
        raise ValueError(f"'{norm}' mean/std differ from the ones stored in the checkpoint")
    print(f"device: {device} | ckpt: {a.ckpt} (epoch {ckpt['epoch']}) | arch: {arch} | norm: {norm} | "
          f"split: {a.split} | limit: {a.limit}\n")

    summary = {}
    for mode in reversed(EVAL_MODES):  # centre first, then multi
        dl = make_loader(a.split, a.batch_size, a.num_workers, a.limit, image_dir=a.data_dir, eval_mode=mode, norm=norm)
        out = predict_images(model, dl, device)  # same function train.py uses for validation
        res = evaluate(out["y_true"], out["y_pred"], dl.dataset.clusters, a.split)
        print_report(res, f"{a.split}, {mode} crop")
        n3 = int((out["n_crops"] == 3).sum())
        print(f"images that used 3 crops: {n3} of {len(out['n_crops'])}\n")
        summary[mode] = res

    keys = {"macro-F1": "macro_f1", "disease-only F1": "disease_macro_f1",
            "late-blight recall": "late_blight_recall", "Other recall": "other_recall",
            "leaf rejected": "leaf_rejected_rate"}
    print("centre -> multi:  " + "   ".join(
        f"{name} {summary['centre'][k]:.3f} -> {summary['multi'][k]:.3f}" for name, k in keys.items()))


if __name__ == "__main__":
    main()
