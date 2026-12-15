# Counting results (final test frames 801-2000)

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| Blobs (background subtraction) | 1200 | 5.36 | 48.15 | 6.94 | -2.26 | 29.98 | 32.23 |
| Blobs + equalization | 1200 | 5.6 | 50.39 | 7.1 | 0.63 | 32.86 | 32.23 |
| YOLO26s | 1200 | 2.96 | 13.98 | 3.74 | 1.06 | 33.29 | 32.23 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (86 frames) | MAE medium (790 frames) | MAE crowded (324 frames) |
|---|---|---|---|
| Blobs (background subtraction) | 5.08 | 4.04 | 8.67 |
| Blobs + equalization | 8.12 | 5.1 | 6.16 |
| YOLO26s | 2.87 | 2.96 | 2.97 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| Blobs (background subtraction) | 15080 | 20891 | 23600 | 0.419 | 0.39 | 0.404 |
| Blobs + equalization | 15142 | 24292 | 23538 | 0.384 | 0.391 | 0.388 |
| YOLO26s | 30292 | 9658 | 8388 | 0.758 | 0.783 | 0.77 |

## Region of interest (ROI) off vs on (box methods)

With the ROI on, only boxes whose head point lies inside the dataset's ROI mask are kept. All annotated heads are already inside it, so the ROI only removes detections, such as mannequins in the corner shop windows.

| method | ROI | MAE | bias | mean_predicted | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Blobs (background subtraction) | off | 5.362 | -2.258 | 29.976 | 15080 | 20891 | 23600 | 0.419 | 0.39 | 0.404 |
| Blobs (background subtraction) | on | 5.908 | -4.279 | 27.951 | 15073 | 18468 | 23603 | 0.449 | 0.39 | 0.417 |
| Blobs + equalization | off | 5.603 | 0.628 | 32.862 | 15142 | 24292 | 23538 | 0.384 | 0.391 | 0.388 |
| Blobs + equalization | on | 5.534 | 0.274 | 32.504 | 15131 | 23874 | 23545 | 0.388 | 0.391 | 0.39 |
| YOLO26s | off | 2.955 | 1.058 | 33.292 | 30292 | 9658 | 8388 | 0.758 | 0.783 | 0.77 |
| YOLO26s | on | 2.818 | 0.352 | 32.582 | 30289 | 8809 | 8387 | 0.775 | 0.783 | 0.779 |

## Near / middle / far (box methods)

Zones by the image row of the head: far people are high in the image and small. Matching is done on the whole frame; precision uses the boxes in a zone, recall the annotated people in it. MAE is the per-frame count error inside the zone.

| method | zone | image_rows | true_people | detections | precision | recall | MAE | bias |
|---|---|---|---|---|---|---|---|---|
| Blobs (background subtraction) | far | y < 110 | 16012 | 13232 | 0.423 | 0.314 | 3.463 | -2.317 |
| Blobs (background subtraction) | middle | 110 <= y < 230 | 8578 | 6967 | 0.44 | 0.348 | 2.586 | -1.342 |
| Blobs (background subtraction) | near | y >= 230 | 14090 | 15772 | 0.407 | 0.502 | 3.338 | 1.402 |
| Blobs + equalization | far | y < 110 | 16012 | 13205 | 0.469 | 0.354 | 3.796 | -2.339 |
| Blobs + equalization | middle | 110 <= y < 230 | 8578 | 7806 | 0.377 | 0.314 | 2.535 | -0.643 |
| Blobs + equalization | near | y >= 230 | 14090 | 18423 | 0.326 | 0.481 | 4.602 | 3.611 |
| YOLO26s | far | y < 110 | 16012 | 15861 | 0.688 | 0.677 | 1.998 | -0.126 |
| YOLO26s | middle | 110 <= y < 230 | 8578 | 9950 | 0.743 | 0.84 | 1.493 | 1.143 |
| YOLO26s | near | y >= 230 | 14090 | 14139 | 0.848 | 0.869 | 1.289 | 0.041 |
