# Validation comparison (2,718 images, multi-crop)

Copied from the Kaggle logs.

| Measure | Scratch CNN (best epoch 37) | ResNet-18 fine-tuned, Stage 1 only | ResNet-18 fine-tuned, Stage 2 (best epoch 7) | ResNet-18 fine-tuned, layer4 only (best epoch 9) | ResNet-18 fine-tuned, everything unfrozen (best epoch 13) |
|---|---|---|---|---|---|
| Macro-F1 (4 classes) | 0.902 | 0.869 | 0.949 | 0.955 | 0.954 |
| Accuracy | 0.891 | 0.853 | 0.943 | 0.950 | 0.948 |
| Disease-only F1 | 0.878 | 0.828 | 0.933 | 0.940 | 0.940 |
| Late-blight recall | 0.897 | 0.789 | 0.931 | 0.927 | 0.924 |
| EB recall | 0.778 | 0.814 | 0.884 | 0.911 | 0.908 |
| Healthy recall | 0.944 | 0.886 | 0.985 | 0.985 | 0.990 |
| LB recall | 0.897 | 0.789 | 0.931 | 0.927 | 0.924 |
| Other recall | 0.978 | 0.991 | 0.998 | 1.000 | 0.998 |
| Leaves wrongly rejected as Other | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 |

Validation only. The best epoch was chosen on validation, so these are slightly optimistic. Healthy has about 101 distinct photos in val, so its numbers are noisy. Test scores for the chosen model are in `test_results.md`.

Stage 1 is identical in all runs (macro-F1 0.869). All three settings are within noise (less than about 1 point). By the tie-break rule fixed beforehand (prefer the one that unfreezes less), layer4 only was chosen as the final model.

Run times: layer3+layer4 734 s, layer4 only 867 s (from its history file), everything 1,143 s. The everything-unfrozen numbers were copied from the Kaggle log, not from a history file.
