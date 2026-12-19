# Test results (one-time score)

## 1. Fine-tuned ResNet-18, layer4 only, epoch 9 (final model)

Model: ResNet-18, layer4 only, epoch 9 (`models/resnet18_ft_layer4/resnet18_ft_best.pt`). 2,718 test images, scored once. Read by eye from Kaggle screenshots.

| Measure | Multi-crop (reported) | Centre crop (reference) |
|---|---|---|
| Macro-F1 (4 classes) | 0.957 | 0.959 |
| Accuracy | 0.952 | 0.954 |
| Disease-only F1 | 0.943 | 0.945 |
| Late-blight recall | 0.932 | 0.928 |
| Leaves wrongly rejected as Other | 0.000 | |

641 of 2,718 images used 3 crops.

### Per class (multi-crop)

| Class | Recall | Precision |
|---|---|---|
| EB | 0.927 | 0.916 |
| Healthy | 0.972 | 0.958 |
| LB | 0.932 | 0.951 |
| Other | 1.000 | 1.000 |

### Confusion matrix (multi-crop; rows true, columns predicted)

| True \ Predicted | EB | Healthy | LB | Other |
|---|---|---|---|---|
| EB | 646 | 15 | 36 | 0 |
| Healthy | 12 | 659 | 7 | 0 |
| LB | 47 | 14 | 832 | 0 |
| Other | 0 | 0 | 0 | 450 |


## 2. Scratch CNN (SmallCNN, 4 classes, epoch 37)

Same 2,718 test images, scored once on Kaggle. Read by eye from Kaggle screenshots.

| Measure | Multi-crop (reported) | Centre crop (reference) |
|---|---|---|
| Macro-F1 (4 classes) | 0.892 | 0.902 |
| Accuracy | 0.881 | 0.891 |
| Disease-only F1 | 0.864 | 0.877 |
| Late-blight recall | 0.898 | 0.900 |
| Other recall | 0.971 | 0.969 |
| Leaves wrongly rejected as Other | 0.001 | |

641 of 2,718 images used 3 crops.

| Class (multi-crop) | Recall | Precision |
|---|---|---|
| EB | 0.788 | 0.906 |
| Healthy | 0.894 | 0.892 |
| LB | 0.898 | 0.807 |
| Other | 0.971 | 0.995 |

| True \ Predicted | EB | Healthy | LB | Other |
|---|---|---|---|---|
| EB | 549 | 22 | 126 | 0 |
| Healthy | 15 | 606 | 57 | 0 |
| LB | 42 | 47 | 802 | 2 |
| Other | 0 | 4 | 9 | 437 |

## 3. Scratch vs fine-tuned on test (multi-crop)

| Measure | Scratch CNN | ResNet-18 fine-tuned (layer4 only) |
|---|---|---|
| Macro-F1 (4 classes) | 0.892 | 0.957 |
| Accuracy | 0.881 | 0.952 |
| Disease-only F1 | 0.864 | 0.943 |
| Late-blight recall | 0.898 | 0.932 |
| EB recall | 0.788 | 0.927 |
| Healthy recall | 0.894 | 0.972 |
| Other recall | 0.971 | 1.000 |

Fine-tuning gains about 6.5 points of macro-F1 and 8 points of disease-only F1 on test, well above the roughly 1-point noise level. The same pattern held on validation. The scratch CNN's multi-crop score is slightly below its centre-crop score, which is within noise.

## Caveats

- The test split was scored once per model.
- Healthy has about 100 distinct photos in test (EB 205, LB 263), so its numbers are noisy.
- The photos come from 3 places in one season.
- Leakage between photos of the same plant cannot be ruled out.
- Real phone photos have not been tested yet.
- The biggest remaining error is early blight vs late blight mix-ups.
