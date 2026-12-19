"""Fine-tune an ImageNet ResNet-18 to our 4 classes, in two stages. Never uses the test split.

  Stage 1: body frozen, only the new head learns. It starts random; training it first means its large
           early errors do not damage the pretrained body.
  Stage 2: unfreeze the last blocks and train them gently (small learning rate), head a bit faster.

Example (tiny smoke test):
  python -m src.train_ft --limit 64 --stage1-epochs 1 --stage2-epochs 1 --weights-path <file> --out-dir <folder>
Full training is meant for Kaggle/Colab (GPU), not for this laptop.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from src.data import (CLASSES, DEFAULT_IMAGE_DIR, EVAL_MODES, NORMS, ROOT, SEED, get_norm, make_loader,
                      seed_everything)
from src.eval import print_report
from src.model import UNFREEZE_OPTIONS, build_resnet18, print_param_counts, set_stage1, set_stage2
from src.train import run_epoch_train, run_eval  # same training step and validation as SmallCNN

ARCH = "resnet18"


def log_epoch(history, stage, epoch, n_epochs, train_loss, val, seconds):
    history.append({"stage": stage, "epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                    "val_macro_f1": val["macro_f1"], "val_disease_macro_f1": val["disease_macro_f1"],
                    "val_lb_recall": val["late_blight_recall"], "val_other_recall": val["other_recall"],
                    "val_leaf_rejected_rate": val["leaf_rejected_rate"], "seconds": seconds})
    print(f"stage {stage} epoch {epoch:2d}/{n_epochs} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
          f"val macro-F1 {val['macro_f1']:.3f} | disease-only F1 {val['disease_macro_f1']:.3f} | "
          f"late-blight recall {val['late_blight_recall']:.3f} | Other recall {val['other_recall']:.3f} | "
          f"leaf rejected {val['leaf_rejected_rate']:.3f} | {seconds:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--weights-path", default=None, help="ImageNet ResNet-18 .pth file (else torchvision downloads it)")
    ap.add_argument("--norm", choices=NORMS, default="imagenet")
    ap.add_argument("--stage1-epochs", type=int, default=5)
    ap.add_argument("--stage1-lr", type=float, default=1e-3)
    ap.add_argument("--stage2-epochs", type=int, default=30)
    ap.add_argument("--unfreeze", choices=UNFREEZE_OPTIONS, default="layer3+layer4")
    ap.add_argument("--body-lr", type=float, default=1e-4, help="stage 2: unfrozen body blocks")
    ap.add_argument("--head-lr", type=float, default=3e-4, help="stage 2: fc")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6, help="stage 2: stop after this many epochs without gain")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke tests)")
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    ap.add_argument("--val-mode", choices=EVAL_MODES, default="multi")
    a = ap.parse_args()
    if a.stage1_epochs < 1 or a.stage2_epochs < 1:
        ap.error("--stage1-epochs and --stage2-epochs must be at least 1")

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | data-dir: {a.data_dir} | norm: {a.norm} | limit: {a.limit}")

    # Only train and val loaders are created: the test split is never touched here.
    train_dl = make_loader("train", a.batch_size, a.num_workers, a.limit, image_dir=a.data_dir, norm=a.norm)
    val_dl = make_loader("val", a.batch_size, a.num_workers, a.limit, image_dir=a.data_dir, eval_mode=a.val_mode,
                         norm=a.norm)
    print(f"train images: {len(train_dl.dataset)} | val images: {len(val_dl.dataset)} | val-mode: {a.val_mode}")

    model = build_resnet18(len(CLASSES), weights_path=a.weights_path).to(device)
    loss_fn = nn.CrossEntropyLoss()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, t0 = [], time.time()

    # ---- STAGE 1: head only, fixed number of epochs, no early stopping ----
    set_stage1(model)
    print_param_counts(model, "stage 1: ")
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=a.stage1_lr, weight_decay=a.weight_decay)
    for epoch in range(1, a.stage1_epochs + 1):
        start = time.time()
        tr_loss = run_epoch_train(model, train_dl, loss_fn, optimizer, device)  # model.train() keeps frozen BN in eval
        val = run_eval(model, val_dl, device)
        log_epoch(history, 1, epoch, a.stage1_epochs, tr_loss, val, time.time() - start)
    stage1_end = val

    # ---- STAGE 2: unfreeze the last blocks; keep the best epoch by 4-class val macro-F1 ----
    set_stage2(model, a.unfreeze)
    print_param_counts(model, f"stage 2 ({a.unfreeze}): ")
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    optimizer = torch.optim.AdamW([{"params": body, "lr": a.body_lr}, {"params": head, "lr": a.head_lr}],
                                  weight_decay=a.weight_decay)
    best_f1, best_epoch, best_state, best_val, bad = -1.0, 0, None, None, 0
    for epoch in range(1, a.stage2_epochs + 1):
        start = time.time()
        tr_loss = run_epoch_train(model, train_dl, loss_fn, optimizer, device)
        val = run_eval(model, val_dl, device)
        log_epoch(history, 2, epoch, a.stage2_epochs, tr_loss, val, time.time() - start)
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            best_state, best_val = copy.deepcopy(model.state_dict()), val
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val macro-F1 gain for {a.patience} epochs")
                break

    # The file says which architecture and normalisation it needs, so score.py cannot mix them up.
    ckpt = out / "resnet18_ft_best.pt"
    torch.save({"state_dict": best_state, "arch": ARCH, "norm_name": a.norm, "norm": get_norm(a.norm, a.data_dir),
                "classes": CLASSES, "stage": 2, "epoch": best_epoch, "val_macro_f1": best_f1,
                "image_dir": Path(a.data_dir).name, "args": vars(a)}, ckpt)
    with open(out / "classes.json", "w") as fh:
        json.dump(CLASSES, fh)
    with open(out / "resnet18_ft_history.json", "w") as fh:
        json.dump({"arch": ARCH, "norm_name": a.norm, "classes": CLASSES, "best_stage2_epoch": best_epoch,
                   "stage1_end": stage1_end, "epochs": history, "args": vars(a)}, fh, indent=2)

    print(f"\ntotal time {time.time() - t0:.0f}s")
    print_report(stage1_end, "end of stage 1 (head only) on val")
    print_report(best_val, f"best stage 2 epoch ({best_epoch}) on val")
    print(f"val macro-F1: stage 1 {stage1_end['macro_f1']:.3f} -> stage 2 {best_f1:.3f} -> saved {ckpt}")


if __name__ == "__main__":
    main()
