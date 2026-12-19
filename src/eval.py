"""Scoring helpers: macro-F1, per-class recall, confusion matrix, clusters per class.

Run `python -m src.eval` from the project root to score the majority-class baseline on val and test.
"""
import collections

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.data import CLASSES, DISEASE_LABELS, OTHER_LABEL, read_splits


@torch.no_grad()  # scoring never updates weights: no gradients
def predict_images(model, loader, device):
    """THE one prediction function for validation (train.py) and testing (score.py).

    loader yields (crops, labels, owner). For every image:
      1. SOFTMAX turns each crop's 3 raw scores into probabilities that sum to 1,
      2. AVERAGE the probabilities of that image's crops (a small "vote" over the places we looked),
      3. ARGMAX picks the class with the highest average.
    Returns a dict with y_true, y_pred, probs (per image), n_crops (per image) and loss
    (cross-entropy of the averaged probabilities). Order = dataset order (loader is not shuffled)."""
    model.eval()  # dropout off
    probs, labels, n_crops = [], [], []
    for crops, y, owner in loader:
        p = torch.softmax(model(crops.to(device)), dim=1).cpu()
        summed = torch.zeros(len(y), p.shape[1]).index_add_(0, owner, p)  # add up crops of the same image
        k = torch.bincount(owner, minlength=len(y))
        probs.append(summed / k[:, None])
        labels.append(y)
        n_crops.append(k)
    probs, labels, n_crops = torch.cat(probs), torch.cat(labels), torch.cat(n_crops)
    loss = -probs[torch.arange(len(labels)), labels].clamp_min(1e-12).log().mean()
    return {"y_true": labels.numpy(), "y_pred": probs.argmax(1).numpy(), "probs": probs.numpy(),
            "n_crops": n_crops.numpy(), "loss": float(loss)}


def evaluate(y_true, y_pred, clusters, split_name: str = "?") -> dict:
    """y_true / y_pred: class indices (0=EB, 1=Healthy, 2=LB, 3=Other). clusters: cluster_id per sample.

    Besides the 4-class scores:
      disease-only macro-F1: keep only images whose TRUE class is EB/Healthy/LB and average the F1 of those
        three. Calling such a leaf "Other" counts as a mistake. Comparable with the old 3-class run.
      Other recall: share of non-leaf photos that were correctly rejected.
      rejected_as_other: per leaf class, the share wrongly thrown out as "Other".
    A rate with no images to compute it on is NaN."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASSES)))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)  # rows = true, cols = predicted
    clusters = np.asarray(clusters)
    n_clusters = {c: int(len(set(clusters[y_true == i]))) for i, c in enumerate(CLASSES)}
    leaf = np.isin(y_true, DISEASE_LABELS)
    disease_f1 = (float(f1_score(y_true[leaf], y_pred[leaf], labels=DISEASE_LABELS, average="macro", zero_division=0))
                  if leaf.any() else float("nan"))
    rate = lambda mask: float((y_pred[mask] == OTHER_LABEL).mean()) if mask.any() else float("nan")
    return {
        "split": split_name,
        "n_images": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": {c: float(rec[i]) for i, c in enumerate(CLASSES)},
        "precision": {c: float(prec[i]) for i, c in enumerate(CLASSES)},
        "late_blight_recall": float(rec[CLASSES.index("LB")]),  # the one that matters most
        "disease_macro_f1": disease_f1,
        "other_recall": rate(y_true == OTHER_LABEL),
        "rejected_as_other": {CLASSES[i]: rate(y_true == i) for i in DISEASE_LABELS},
        "leaf_rejected_rate": rate(leaf),
        "support": {c: int(support[i]) for i, c in enumerate(CLASSES)},
        "clusters_per_class": n_clusters,
        "confusion_matrix": cm.tolist(),
    }


def print_report(r: dict, title: str = "") -> None:
    print(f"=== {title or r['split']}  ({r['n_images']} images) ===")
    print(f"macro-F1: {r['macro_f1']:.3f}   accuracy: {r['accuracy']:.3f}")
    print(f"LATE-BLIGHT recall: {r['late_blight_recall']:.3f}")
    print(f"disease-only macro-F1 (leaf photos only): {r['disease_macro_f1']:.3f}")
    print(f"Other recall (non-leaf correctly rejected): {r['other_recall']:.3f}")
    print(f"leaf photos wrongly rejected as Other: {r['leaf_rejected_rate']:.3f}   ("
          + "  ".join(f"{c}={v:.3f}" for c, v in r["rejected_as_other"].items()) + ")")
    print("per-class recall:   " + "  ".join(f"{c}={v:.3f}" for c, v in r["recall"].items()))
    print("per-class precision:" + "  ".join(f"{c}={v:.3f}" for c, v in r["precision"].items()))
    print("images / distinct clusters per class (this split): "
          + "  ".join(f"{c}={r['support'][c]}/{r['clusters_per_class'][c]}" for c in CLASSES))
    print("confusion matrix (rows = true, cols = predicted; order " + ", ".join(CLASSES) + "):")
    for c, row in zip(CLASSES, r["confusion_matrix"]):
        print(f"  {c:8s}" + "".join(f"{v:7d}" for v in row))
    print()


def majority_baseline():
    """Predict the most common TRAIN class for every image; score on val and test."""
    train = read_splits("train")
    majority = collections.Counter(r["class"] for r in train).most_common(1)[0][0]
    print(f"majority class in train: {majority}\n")
    out = {}
    for split in ("val", "test"):
        rows = read_splits(split)
        y_true = [CLASSES.index(r["class"]) for r in rows]
        y_pred = [CLASSES.index(majority)] * len(rows)
        out[split] = evaluate(y_true, y_pred, [r["cluster_id"] for r in rows], split)
        print_report(out[split], f"majority baseline ({majority}) on {split}")
    return out


if __name__ == "__main__":
    majority_baseline()
