"""One shared matching function for every detection method.

Mall has head dots, not boxes, so a detection is correct when a ground-truth head
lies inside its box. Each box may claim at most one head and each head at most one
box (one-to-one), and the Hungarian algorithm (``linear_sum_assignment``) finds the
largest such set of pairs. This is the matching rule used in the YOLO notebook, moved here so
blobs, blobs + edges, Haar and YOLO are all scored the same way.

Boxes are always (x1, y1, x2, y2). Use ``xywh_to_xyxy`` for OpenCV-style
(x, y, w, h) boxes such as the connected-component boxes of background subtraction.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def xywh_to_xyxy(boxes):
    """Convert (x, y, w, h) boxes to (x1, y1, x2, y2)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    out = boxes.copy()
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def box_head_points(boxes, head_offset=0.1):
    """Estimated head point of each (x1, y1, x2, y2) box: top-centre, 10% down the box."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    y = boxes[:, 1] + head_offset * (boxes[:, 3] - boxes[:, 1])
    return np.column_stack([x, y])


def head_in_box(boxes, heads, upper_fraction=None):
    """Return a (boxes, heads) bool matrix: True where the head lies in the box.

    ``upper_fraction`` optionally restricts the valid area to the top part of the
    box (for example 0.5 = top half), a stricter rule that stops a tall box from
    claiming a neighbour's head.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.asarray(heads, dtype=float).reshape(-1, 2)
    x1, y1, x2, y2 = (boxes[:, k:k + 1] for k in range(4))
    if upper_fraction is not None:
        y2 = y1 + (y2 - y1) * upper_fraction
    hx, hy = heads[:, 0][None, :], heads[:, 1][None, :]
    return (x1 <= hx) & (hx <= x2) & (y1 <= hy) & (hy <= y2)


def match(boxes, heads, upper_fraction=None):
    """Match boxes to heads one-to-one and return TP, FP, FN and the pairs.

    Returns a dict with ``TP``, ``FP``, ``FN``, ``predicted``, ``ground_truth`` and
    ``pairs`` (list of (box_index, head_index)).
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.asarray(heads, dtype=float).reshape(-1, 2)
    n_boxes, n_heads = len(boxes), len(heads)

    pairs = []
    if n_boxes and n_heads:
        valid = head_in_box(boxes, heads, upper_fraction)
        # Cost 0 for a valid pair, 1 otherwise: the minimum-cost assignment is the
        # maximum number of valid one-to-one pairs.
        rows, cols = linear_sum_assignment((~valid).astype(int))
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
    """Precision, recall and F1 from TP/FP/FN totals (0 when undefined)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "F1": f1}


def evaluate_frame(boxes, heads, upper_fraction=None):
    """Per-frame result: counts, TP/FP/FN, precision/recall/F1 and count error.

    Same output columns as ``evaluate_detections`` in the YOLO notebook, so results line up.
    """
    result = match(boxes, heads, upper_fraction)
    result.pop("pairs")
    result.update(detection_scores(result["TP"], result["FP"], result["FN"]))
    result["count_error"] = result["predicted"] - result["ground_truth"]
    result["absolute_error"] = abs(result["count_error"])
    return result
