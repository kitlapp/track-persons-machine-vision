# Counting results (development frames 401-800)

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| dual_vertical | 400 | 5.73 | 56.3 | 7.5 | -2.72 | 30.48 | 33.2 |
| ROI + equalization + dual_vertical | 400 | 4.75 | 37.09 | 6.09 | 0.29 | 33.48 | 33.2 |
| YOLO26s | 400 | 2.22 | 7.97 | 2.82 | 0.19 | 33.38 | 33.2 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (41 frames) | MAE medium (225 frames) | MAE crowded (134 frames) |
|---|---|---|---|
| ROI + equalization + dual_vertical | 3.51 | 4.14 | 6.16 |
| YOLO26s | 1.51 | 2.26 | 2.37 |
| dual_vertical | 3.54 | 4.03 | 9.25 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| dual_vertical | 5109 | 7081 | 8169 | 0.419 | 0.385 | 0.401 |
| ROI + equalization + dual_vertical | 5123 | 8270 | 8155 | 0.383 | 0.386 | 0.384 |
| YOLO26s | 10339 | 3014 | 2939 | 0.774 | 0.779 | 0.776 |

## Region of interest (ROI) off vs on (box methods)

With the ROI on, only boxes whose head point lies inside the dataset's ROI mask are kept. All annotated heads are already inside it, so the ROI only removes detections, such as mannequins in the corner shop windows. ROI + equalization + dual_vertical already applies the ROI to the pixels before thresholding, so for it this is not a like-for-like change.

| method | ROI | MAE | bias | mean_predicted | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| dual_vertical | off | 5.73 | -2.72 | 30.475 | 5109 | 7081 | 8169 | 0.419 | 0.385 | 0.401 |
| dual_vertical | on | 6.542 | -4.798 | 28.398 | 5108 | 6251 | 8170 | 0.45 | 0.385 | 0.415 |
| ROI + equalization + dual_vertical | off | 4.752 | 0.288 | 33.482 | 5123 | 8270 | 8155 | 0.383 | 0.386 | 0.384 |
| ROI + equalization + dual_vertical | on | 4.698 | -0.092 | 33.102 | 5119 | 8122 | 8159 | 0.387 | 0.386 | 0.386 |
| YOLO26s | off | 2.218 | 0.188 | 33.382 | 10339 | 3014 | 2939 | 0.774 | 0.779 | 0.776 |
| YOLO26s | on | 2.165 | -0.34 | 32.855 | 10339 | 2803 | 2939 | 0.787 | 0.779 | 0.783 |

## Near / middle / far (box methods)

Zones by the image row of the head: far people are high in the image and small. Matching is done on the whole frame; precision uses the boxes in a zone, recall the annotated people in it. MAE is the per-frame count error inside the zone.

| method | zone | image_rows | true_people | detections | precision | recall | MAE | bias |
|---|---|---|---|---|---|---|---|---|
| dual_vertical | far | y < 110 | 5197 | 4315 | 0.338 | 0.255 | 3.695 | -2.205 |
| dual_vertical | middle | 110 <= y < 230 | 2956 | 2375 | 0.42 | 0.37 | 2.828 | -1.452 |
| dual_vertical | near | y >= 230 | 5125 | 5500 | 0.482 | 0.525 | 3.242 | 0.938 |
| ROI + equalization + dual_vertical | far | y < 110 | 5197 | 4239 | 0.395 | 0.295 | 4.035 | -2.395 |
| ROI + equalization + dual_vertical | middle | 110 <= y < 230 | 2956 | 2774 | 0.375 | 0.372 | 2.53 | -0.455 |
| ROI + equalization + dual_vertical | near | y >= 230 | 5125 | 6380 | 0.378 | 0.485 | 4.093 | 3.138 |
| YOLO26s | far | y < 110 | 5197 | 4039 | 0.713 | 0.62 | 3.205 | -2.895 |
| YOLO26s | middle | 110 <= y < 230 | 2956 | 3927 | 0.691 | 0.862 | 2.538 | 2.428 |
| YOLO26s | near | y >= 230 | 5125 | 5387 | 0.881 | 0.891 | 1.52 | 0.655 |
