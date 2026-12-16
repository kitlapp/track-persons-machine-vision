# Counting results (development frames 401-800, only inside the dataset's region of interest (ROI))

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| dual_vertical | 400 | 6.54 | 73.21 | 8.56 | -4.8 | 28.4 | 33.2 |
| ROI + equalization + dual_vertical | 400 | 4.7 | 36.07 | 6.01 | -0.09 | 33.1 | 33.2 |
| YOLO26s | 400 | 2.16 | 7.45 | 2.73 | -0.34 | 32.85 | 33.2 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (41 frames) | MAE medium (225 frames) | MAE crowded (134 frames) |
|---|---|---|---|
| ROI + equalization + dual_vertical | 3.41 | 4.09 | 6.11 |
| YOLO26s | 1.61 | 2.13 | 2.4 |
| dual_vertical | 2.8 | 4.28 | 11.49 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| dual_vertical | 5108 | 6251 | 8170 | 0.45 | 0.385 | 0.415 |
| ROI + equalization + dual_vertical | 5119 | 8122 | 8159 | 0.387 | 0.386 | 0.386 |
| YOLO26s | 10339 | 2803 | 2939 | 0.787 | 0.779 | 0.783 |
