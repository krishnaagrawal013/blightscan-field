"""Train SmallCNN on the TRAIN split, validate on VAL after every epoch. Never uses the test split.

Example (tiny smoke test):  python -m src.train --limit 64 --epochs 2 --out-dir <folder>
Full training is meant for Kaggle/Colab (GPU), not for this laptop.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import (CLASSES, DEFAULT_IMAGE_DIR, EVAL_MODES, ROOT, SEED, load_norm_stats, make_loader,
                      seed_everything)
from src.eval import evaluate, predict_images, print_report
from src.model import SmallCNN, count_params


def run_epoch_train(model, loader, loss_fn, optimizer, device):
    model.train()  # train mode: dropout is active
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()          # clear the gradients from the previous step
        logits = model(x)              # forward pass: image -> 3 raw scores
        loss = loss_fn(logits, y)      # LOSS: cross-entropy = how surprised the model is by the true label
        loss.backward()                # BACKWARD: gradient of the loss for every weight (backpropagation)
        optimizer.step()               # OPTIMIZER STEP: nudge every weight a little against its gradient
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def run_eval(model, loader, device, split_name="val"):
    # VALIDATION WITHOUT UPDATES: predict_images runs with no gradients and dropout off, and averages
    # the crop probabilities per image. score.py uses the very same function.
    out = predict_images(model, loader, device)
    res = evaluate(out["y_true"], out["y_pred"], loader.dataset.clusters, split_name)
    res["loss"] = out["loss"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8, help="stop after this many epochs without val macro-F1 gain")
    ap.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke tests)")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    ap.add_argument("--val-mode", choices=EVAL_MODES, default="multi",
                    help="multi: 3 crops for wide val photos (probabilities averaged); centre: 1 centre crop")
    a = ap.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | data-dir: {a.data_dir} | limit: {a.limit}")

    # Only train and val loaders are created: the test split is never touched here.
    train_dl = make_loader("train", a.batch_size, a.num_workers, a.limit, image_dir=a.data_dir)
    # val-mode only changes how VAL photos are cropped (and so which epoch is "best"), never training
    val_dl = make_loader("val", a.batch_size, a.num_workers, a.limit, image_dir=a.data_dir, eval_mode=a.val_mode)
    print(f"train images: {len(train_dl.dataset)} | val images: {len(val_dl.dataset)} | val-mode: {a.val_mode}")

    model = SmallCNN().to(device)
    print(f"SmallCNN parameters: {count_params(model):,}")
    loss_fn = nn.CrossEntropyLoss()
    # AdamW = Adam (per-weight adaptive step size) + weight decay (gently shrinks weights -> less over-fitting)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch, best_state, best_val, bad, history = -1.0, 0, None, None, 0, []
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        tr_loss = run_epoch_train(model, train_dl, loss_fn, optimizer, device)
        val = run_eval(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val["loss"],
                        "val_macro_f1": val["macro_f1"], "val_lb_recall": val["late_blight_recall"],
                        "val_disease_macro_f1": val["disease_macro_f1"], "val_other_recall": val["other_recall"]})
        print(f"epoch {epoch:2d}/{a.epochs} | train loss {tr_loss:.4f} | val loss {val['loss']:.4f} | "
              f"val macro-F1 {val['macro_f1']:.3f} | val late-blight recall {val['late_blight_recall']:.3f} | "
              f"disease-only F1 {val['disease_macro_f1']:.3f} | Other recall {val['other_recall']:.3f} | "
              f"{time.time() - t0:.0f}s")
        # EARLY STOPPING: keep the weights of the epoch with the best 4-class val macro-F1; stop when it stalls
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            best_state, best_val = copy.deepcopy(model.state_dict()), val
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val macro-F1 gain for {a.patience} epochs")
                break

    ckpt = out / "smallcnn_best.pt"
    torch.save({"state_dict": best_state, "epoch": best_epoch, "val_macro_f1": best_f1, "classes": CLASSES,
                "image_dir": Path(a.data_dir).name, "norm": load_norm_stats(a.data_dir), "args": vars(a)}, ckpt)
    with open(out / "classes.json", "w") as fh:  # label number -> name, for the app that loads the model
        json.dump(CLASSES, fh)
    with open(out / "smallcnn_history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    print(f"\nbest epoch {best_epoch} (val macro-F1 {best_f1:.3f}) -> saved {ckpt}")
    print_report(best_val, f"best epoch ({best_epoch}) on val")


if __name__ == "__main__":
    main()
