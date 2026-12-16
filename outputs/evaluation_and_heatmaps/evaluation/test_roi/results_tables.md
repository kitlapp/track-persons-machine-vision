# Counting results (final test frames 801-2000, only inside the dataset's region of interest (ROI))

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| dual_vertical | 1200 | 5.91 | 59.69 | 7.73 | -4.28 | 27.95 | 32.23 |
| ROI + equalization + dual_vertical | 1200 | 5.53 | 49.13 | 7.01 | 0.27 | 32.5 | 32.23 |
| YOLO26s | 1200 | 2.84 | 13.08 | 3.62 | 0.48 | 32.71 | 32.23 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (86 frames) | MAE medium (790 frames) | MAE crowded (324 frames) |
|---|---|---|---|
| ROI + equalization + dual_vertical | 7.83 | 5.01 | 6.21 |
| YOLO26s | 2.7 | 2.77 | 3.05 |
| dual_vertical | 4.01 | 4.15 | 10.7 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| dual_vertical | 15073 | 18468 | 23603 | 0.449 | 0.39 | 0.417 |
| ROI + equalization + dual_vertical | 15131 | 23874 | 23545 | 0.388 | 0.391 | 0.39 |
| YOLO26s | 30289 | 8962 | 8387 | 0.772 | 0.783 | 0.777 |
