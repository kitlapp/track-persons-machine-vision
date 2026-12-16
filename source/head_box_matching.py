"""Shared one-to-one head-in-box matching (Hungarian algorithm) used for every method."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def xywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    out = boxes.copy()
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def box_head_points(boxes, head_offset=0.1):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    y = boxes[:, 1] + head_offset * (boxes[:, 3] - boxes[:, 1])
    return np.column_stack([x, y])


def head_in_box(boxes, heads, upper_fraction=None):
    """Return a (boxes, heads) bool matrix: True where the head lies in the box."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.asarray(heads, dtype=float).reshape(-1, 2)
    x1, y1, x2, y2 = (boxes[:, k:k + 1] for k in range(4))
    if upper_fraction is not None:
        y2 = y1 + (y2 - y1) * upper_fraction
    hx, hy = heads[:, 0][None, :], heads[:, 1][None, :]
    # right and bottom edges excluded, as in the team notebooks
    return (x1 <= hx) & (hx < x2) & (y1 <= hy) & (hy < y2)


def match(boxes, heads, upper_fraction=None):
    """Match boxes to heads one-to-one and return TP, FP, FN and the pairs."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.asarray(heads, dtype=float).reshape(-1, 2)
    n_boxes, n_heads = len(boxes), len(heads)

    pairs = []
    if n_boxes and n_heads:
        valid = head_in_box(boxes, heads, upper_fraction)
        # same cost as the team notebooks: distance from the head dot to the box's head point
        # (20% down the box) for valid pairs, 1e6 otherwise, so the most pairs are found first
        points = box_head_points(boxes, 0.2)
        dist = np.hypot(heads[None, :, 0] - points[:, None, 0], heads[None, :, 1] - points[:, None, 1])
        cost = np.where(valid, dist, 1e6)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]

    tp = len(pairs)
    return {
        "ground_truth": n_heads,
        "predicted": n_boxes,
        "TP": tp,
        "FP": n_boxes - tp,
        "FN": n_heads - tp,
        "pairs": pairs,
    }


def detection_scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "F1": f1}


def evaluate_frame(boxes, heads, upper_fraction=None):
    result = match(boxes, heads, upper_fraction)
    result.pop("pairs")
    result.update(detection_scores(result["TP"], result["FP"], result["FN"]))
    result["count_error"] = result["predicted"] - result["ground_truth"]
    result["absolute_error"] = abs(result["count_error"])
    return result
