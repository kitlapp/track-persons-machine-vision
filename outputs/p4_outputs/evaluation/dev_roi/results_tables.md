# Counting results (development frames 401-800, only inside the dataset's region of interest (ROI))

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| YOLO26n | 400 | 2.38 | 9.55 | 3.09 | -0.11 | 33.09 | 33.2 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (41 frames) | MAE medium (225 frames) | MAE crowded (134 frames) |
|---|---|---|---|
| YOLO26n | 1.8 | 2.24 | 2.78 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| YOLO26n | 10036 | 3199 | 3242 | 0.758 | 0.756 | 0.757 |

## Notes

- Blobs (dual_vertical): count-only, cannot be limited to the ROI (skipped)
- Blobs + split (dual_vertical_split): count-only, cannot be limited to the ROI (skipped)
- Blobs + edges: no results exported yet
- Haar cascade: no results exported yet
