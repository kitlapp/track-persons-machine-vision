# Counting results (development frames 401-800, only inside the dataset's region of interest (ROI))

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| Blobs (background subtraction) | 400 | 6.54 | 73.21 | 8.56 | -4.8 | 28.4 | 33.2 |
| Blobs + equalization | 400 | 4.7 | 36.07 | 6.01 | -0.09 | 33.1 | 33.2 |
| YOLO26s | 400 | 2.19 | 7.51 | 2.74 | -0.51 | 32.68 | 33.2 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (41 frames) | MAE medium (225 frames) | MAE crowded (134 frames) |
|---|---|---|---|
| Blobs (background subtraction) | 2.8 | 4.28 | 11.49 |
| Blobs + equalization | 3.41 | 4.09 | 6.11 |
| YOLO26s | 1.76 | 2.12 | 2.43 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| Blobs (background subtraction) | 5108 | 6251 | 8170 | 0.45 | 0.385 | 0.415 |
| Blobs + equalization | 5119 | 8122 | 8159 | 0.387 | 0.386 | 0.386 |
| YOLO26s | 10339 | 2734 | 2939 | 0.791 | 0.779 | 0.785 |
