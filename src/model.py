"""The two models:
  SmallCNN - a tiny CNN built from scratch (baseline for learning).
  ResNet-18 - TRANSFER LEARNING: a bigger network already trained on ImageNet (1.2 million photos),
              which we FINE-TUNE to our 4 classes.

Run `python -m src.model` for the shape and parameter checks (no internet needed).
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights
from torchvision.models.resnet import BasicBlock, ResNet

from src.data import CLASSES  # the single list of classes: EB, Healthy, LB, Other

ARCHS = ("smallcnn", "resnet18")
UNFREEZE_OPTIONS = ("layer4", "layer3+layer4", "all")


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        # FILTER (convolution): c_out small 3x3 filters slide over the image. Each filter looks for one
        # local pattern (edge, colour blob, spot...) and gives one "feature map". padding=1 + stride=1
        # keeps height and width the same.
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1),
        # ReLU: keeps positive responses, sets negatives to 0. This non-linearity is what lets stacked
        # layers learn more than one big linear filter.
        nn.ReLU(inplace=True),
        # POOLING: keep the strongest value in every 2x2 window -> height and width halve. The map gets
        # smaller (cheaper) and a little tolerant to small shifts of the pattern.
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class SmallCNN(nn.Module):
    """4 conv blocks (3->16->32->64->128 channels) + global average pooling + dropout + linear."""

    def __init__(self, n_classes: int = len(CLASSES), dropout: float = 0.3):
        super().__init__()
        # Early blocks see edges and colours; later blocks combine them into bigger shapes (spots, lesions).
        self.block1 = conv_block(3, 16)
        self.block2 = conv_block(16, 32)
        self.block3 = conv_block(32, 64)
        self.block4 = conv_block(64, 128)
        # GLOBAL AVERAGE POOLING: average each of the 128 feature maps to ONE number ("how much of
        # this pattern is in the image?"). Works for any input size and needs no big flatten layer.
        self.gap = nn.AdaptiveAvgPool2d(1)
        # DROPOUT: during training randomly zero 30% of the 128 numbers so the model cannot lean on
        # a few of them (less over-fitting). Does nothing in eval mode.
        self.dropout = nn.Dropout(dropout)
        # HEAD: one score per class (EB, Healthy, LB, Other). "Other" lets the model say
        # "not a potato leaf". Raw scores ("logits"): NO softmax here, because the cross-entropy loss
        # applies softmax itself (more stable).
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.gap(x).flatten(1)  # (B, 128, 1, 1) -> (B, 128)
        return self.fc(self.dropout(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_param_counts(model: nn.Module, label: str = "") -> None:
    print(f"{label}trainable parameters: {count_trainable(model):,} of {count_params(model):,}")


class ResNet18(ResNet):
    """torchvision's ResNet-18 (same layer names, so its weight files load) with one change to train().

    FROZEN BATCHNORM: a BatchNorm layer keeps a running mean/variance of what it has seen. These are not
    "weights", so requires_grad=False does NOT stop them: in train mode every batch still overwrites them,
    and the frozen part of the network would slowly change anyway. So after switching to train mode we put
    every FROZEN BatchNorm layer back into eval mode (it uses, and keeps, its ImageNet statistics).
    Unfrozen BatchNorm layers train normally."""

    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2])  # = ResNet-18, 1000 ImageNet classes for now

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                    m.eval()
        return self


def build_resnet18(n_classes: int = len(CLASSES), pretrained: bool = True, weights_path=None) -> ResNet18:
    """ResNet-18 with a new head for our classes.

    weights_path: load this ImageNet state-dict file (no internet needed).
    else pretrained=True: torchvision's IMAGENET1K_V1 weights (downloads once).
    else: random weights (only useful when a checkpoint is loaded right after)."""
    model = ResNet18()
    if weights_path is not None:
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    elif pretrained:
        model.load_state_dict(ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True))
    # NEW HEAD: replace the 1000-class ImageNet layer. It starts random, so it must be trained.
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n_classes))
    return model


def set_stage1(model: nn.Module) -> None:
    """STAGE 1: freeze the whole body, train only the new head (fc)."""
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")


def set_stage2(model: nn.Module, unfreeze: str = "layer3+layer4") -> None:
    """STAGE 2: also unfreeze the last blocks (they hold the most task-specific features; the early
    blocks see edges and colours, which carry over from ImageNet as they are)."""
    if unfreeze not in UNFREEZE_OPTIONS:
        raise ValueError(f"unfreeze must be one of {UNFREEZE_OPTIONS}, not '{unfreeze}'")
    blocks = ("fc",) + tuple(unfreeze.split("+"))
    for name, p in model.named_parameters():
        p.requires_grad = unfreeze == "all" or name.split(".")[0] in blocks


if __name__ == "__main__":
    # Shape test: one dummy batch of 4 RGB images, 224x224
    torch.manual_seed(42)
    m = SmallCNN().eval()
    x = torch.randn(4, 3, 224, 224)
    print("input          ", tuple(x.shape))
    for name in ("block1", "block2", "block3", "block4"):
        x = getattr(m, name)(x)
        print(f"after {name}   ", tuple(x.shape))
    x = m.gap(x).flatten(1)
    print("after GAP      ", tuple(x.shape))
    x = m.fc(m.dropout(x))
    print("after Linear   ", tuple(x.shape))
    assert m(torch.randn(4, 3, 224, 224)).shape == (4, 4)
    n = count_params(m)
    print("total parameters:", f"{n:,}")
    assert n == 97_956, n  # 97,440 conv + Linear 128*4+4 = 516
    print("OK: matches the expected 97,956")

    print("\nResNet-18 (random weights: only shapes and counts are checked here)")
    r = build_resnet18(pretrained=False).eval()
    assert r(torch.randn(4, 3, 224, 224)).shape == (4, 4)
    print("output shape    (4, 4)")
    assert count_params(r) == 11_178_564, count_params(r)
    set_stage1(r)
    print_param_counts(r, "stage 1: ")
    assert count_trainable(r) == 2_052  # Linear 512*4+4; Dropout has none
    for option in UNFREEZE_OPTIONS:
        set_stage2(r, option)
        print_param_counts(r, f"stage 2 ({option}): ")
    assert count_trainable(r) == 11_178_564  # "all"
    print("OK: ResNet-18 checks passed")
