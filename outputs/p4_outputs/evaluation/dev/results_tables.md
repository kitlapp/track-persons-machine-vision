# Counting results (development frames 401-800)

## Count error

| method | frames | MAE | MSE | RMSE | bias | mean_predicted | mean_true |
|---|---|---|---|---|---|---|---|
| Blobs (dual_vertical) | 400 | 5.73 | 56.3 | 7.5 | -2.72 | 30.48 | 33.2 |
| Blobs + split (dual_vertical_split) | 400 | 5.38 | 48.48 | 6.96 | -0.82 | 32.38 | 33.2 |
| YOLO26n | 400 | 2.45 | 9.96 | 3.16 | 0.32 | 33.52 | 33.2 |

## Quiet (<25) vs crowded (>35) frames

| method | MAE quiet (41 frames) | MAE medium (225 frames) | MAE crowded (134 frames) |
|---|---|---|---|
| Blobs (dual_vertical) | 3.54 | 4.03 | 9.25 |
| Blobs + split (dual_vertical_split) | 4.05 | 4.37 | 7.49 |
| YOLO26n | 1.98 | 2.41 | 2.67 |

## Detection quality (one-to-one head-in-box matching)

| method | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| YOLO26n | 10037 | 3370 | 3241 | 0.749 | 0.756 | 0.752 |

## Region of interest (ROI) off vs on (box methods)

With the ROI on, only boxes whose head point lies inside the dataset's ROI mask are kept. All annotated heads are already inside it, so the ROI only removes detections, such as mannequins in the corner shop windows. Count-only methods (blobs) cannot be re-filtered.

| method | ROI | MAE | bias | mean_predicted | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26n | off | 2.452 | 0.322 | 33.518 | 10037 | 3370 | 3241 | 0.749 | 0.756 | 0.752 |
| YOLO26n | on | 2.378 | -0.108 | 33.088 | 10036 | 3199 | 3242 | 0.758 | 0.756 | 0.757 |

## Near / middle / far (box methods)

Zones by the image row of the head: far people are high in the image and small. Matching is done on the whole frame; precision uses the boxes in a zone, recall the annotated people in it. MAE is the per-frame count error inside the zone.

| method | zone | image_rows | true_people | detections | precision | recall | MAE | bias |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | far | y < 110 | 5197 | 4591 | 0.684 | 0.601 | 2.415 | -1.515 |
| YOLO26n | middle | 110 <= y < 230 | 2956 | 3471 | 0.707 | 0.834 | 1.462 | 1.288 |
| YOLO26n | near | y >= 230 | 5125 | 5345 | 0.831 | 0.868 | 1.58 | 0.55 |

## Notes

- Blobs (dual_vertical): no boxes file, precision/recall not computed
- Blobs + split (dual_vertical_split): no boxes file, precision/recall not computed
- Blobs + edges: no results exported yet
- Haar cascade: no results exported yet
