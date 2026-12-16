# Counting results (final test frames 801-2000)

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| dual_vertical | 1200 | 5.36 | 48.15 | 6.94 | -2.26 | 29.98 | 32.23 |
| ROI + equalization + dual_vertical | 1200 | 5.6 | 50.39 | 7.1 | 0.63 | 32.86 | 32.23 |
| YOLO26s | 1200 | 2.96 | 13.98 | 3.74 | 1.06 | 33.29 | 32.23 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (86 frames) | MAE medium (790 frames) | MAE crowded (324 frames) |
|---|---|---|---|
| ROI + equalization + dual_vertical | 8.12 | 5.1 | 6.16 |
| YOLO26s | 2.87 | 2.96 | 2.97 |
| dual_vertical | 5.08 | 4.04 | 8.67 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| dual_vertical | 15080 | 20891 | 23600 | 0.419 | 0.39 | 0.404 |
| ROI + equalization + dual_vertical | 15142 | 24292 | 23538 | 0.384 | 0.391 | 0.388 |
| YOLO26s | 30292 | 9658 | 8388 | 0.758 | 0.783 | 0.77 |

## Region of interest (ROI) off vs on (box methods)

With the ROI on, only boxes whose head point lies inside the dataset's ROI mask are kept. All annotated heads are already inside it, so the ROI only removes detections, such as mannequins in the corner shop windows. ROI + equalization + dual_vertical already applies the ROI to the pixels before thresholding, so for it this is not a like-for-like change.

| method | ROI | MAE | bias | mean_predicted | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| dual_vertical | off | 5.362 | -2.258 | 29.976 | 15080 | 20891 | 23600 | 0.419 | 0.39 | 0.404 |
| dual_vertical | on | 5.908 | -4.279 | 27.951 | 15073 | 18468 | 23603 | 0.449 | 0.39 | 0.417 |
| ROI + equalization + dual_vertical | off | 5.603 | 0.628 | 32.862 | 15142 | 24292 | 23538 | 0.384 | 0.391 | 0.388 |
| ROI + equalization + dual_vertical | on | 5.534 | 0.274 | 32.504 | 15131 | 23874 | 23545 | 0.388 | 0.391 | 0.39 |
| YOLO26s | off | 2.955 | 1.058 | 33.292 | 30292 | 9658 | 8388 | 0.758 | 0.783 | 0.77 |
| YOLO26s | on | 2.844 | 0.479 | 32.709 | 30289 | 8962 | 8387 | 0.772 | 0.783 | 0.777 |

## Near / middle / far (box methods)

Zones by the image row of the head: far people are high in the image and small. Matching is done on the whole frame; precision uses the boxes in a zone, recall the annotated people in it. MAE is the per-frame count error inside the zone.

| method | zone | image_rows | true_people | detections | precision | recall | MAE | bias |
|---|---|---|---|---|---|---|---|---|
| dual_vertical | far | y < 110 | 16012 | 13232 | 0.423 | 0.333 | 3.463 | -2.317 |
| dual_vertical | middle | 110 <= y < 230 | 8578 | 6967 | 0.44 | 0.341 | 2.586 | -1.342 |
| dual_vertical | near | y >= 230 | 14090 | 15772 | 0.407 | 0.485 | 3.338 | 1.402 |
| ROI + equalization + dual_vertical | far | y < 110 | 16012 | 13205 | 0.469 | 0.368 | 3.796 | -2.339 |
| ROI + equalization + dual_vertical | middle | 110 <= y < 230 | 8578 | 7806 | 0.377 | 0.329 | 2.535 | -0.643 |
| ROI + equalization + dual_vertical | near | y >= 230 | 14090 | 18423 | 0.326 | 0.456 | 4.602 | 3.611 |
| YOLO26s | far | y < 110 | 16012 | 14437 | 0.706 | 0.677 | 2.424 | -1.312 |
| YOLO26s | middle | 110 <= y < 230 | 8578 | 10755 | 0.699 | 0.849 | 2.094 | 1.814 |
| YOLO26s | near | y >= 230 | 14090 | 14758 | 0.853 | 0.863 | 1.478 | 0.557 |
