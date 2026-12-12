"""Evaluate every counting method the same way.

For each method this script reads its per-frame counts (and its boxes, when the
method exports them) and writes:

- count_metrics.csv       MAE, MSE, RMSE, bias, mean predicted/true per method
- crowd_breakdown.csv     the same metrics for quiet (<25), medium and crowded (>35) frames
- detection_metrics.csv   precision, recall, F1 from the shared matching function
                          (methods with boxes only; needs mall_gt.mat)
- per_frame.csv           one row per method and frame
- roi_comparison.csv      box methods with the ROI mask off vs on
- zone_metrics.csv        box methods: precision, recall and count error for far /
                          middle / near people
- results_tables.md       the tables above, formatted for the report

Run from the project root:

    uv run --locked python -m source.p4_evaluate              # development frames 401-800
    uv run --locked python -m source.p4_evaluate --roi        # same, only inside the ROI mask
    uv run --locked python -m source.p4_evaluate --split test --unlock-test   # final run only

Adding a method: add an entry to METHODS. A counts file needs ``frame`` and a
predicted-count column; a boxes file needs ``frame, x1, y1, x2, y2``. Missing
files are skipped with a note, so Haar and blobs + edges join automatically once
their results are exported to the paths below.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from source.p4_matching import box_head_points, detection_scores, evaluate_frame, match
from source.p4_common import (
    CROWDED_ABOVE,
    OUTPUTS,
    QUIET_BELOW,
    crowd_level,
    frame_range,
    ground_truth_available,
    inside_roi,
    load_heads,
)

# Folders where each method exports its results.
BLOBS_DIR = OUTPUTS / "p1_v6_outputs"
YOLO_DIR = OUTPUTS / "p2_yolo_outputs"
HAAR_DIR = OUTPUTS / "p2_haar_outputs"
EDGES_DIR = OUTPUTS / "p3_edges_outputs"

# One entry per method. Paths are per split; ``None`` means not exported yet.
# ``filter`` selects rows of a shared file (the blob results store several variants in one CSV).
METHODS = [
    {
        "name": "Blobs (dual_vertical)",
        "family": "Classical: background subtraction",
        "counts": {"dev": BLOBS_DIR / "all_development_counts.csv", "test": BLOBS_DIR / "final_test_counts.csv"},
        "filter": {"method": "dual_vertical"},
        "predicted": "predicted",
        "boxes": {"dev": BLOBS_DIR / "development_boxes.csv", "test": BLOBS_DIR / "final_test_boxes.csv"},
    },
    {
        "name": "Blobs + split (dual_vertical_split)",
        "family": "Classical: background subtraction",
        "counts": {"dev": BLOBS_DIR / "all_development_counts.csv", "test": BLOBS_DIR / "final_test_counts.csv"},
        "filter": {"method": "dual_vertical_split"},
        "predicted": "predicted",
        "boxes": {"dev": BLOBS_DIR / "development_split_boxes.csv", "test": BLOBS_DIR / "final_test_split_boxes.csv"},
    },
    {
        "name": "Blobs + edges",
        "family": "Classical: background subtraction + Canny",
        "counts": {"dev": EDGES_DIR / "development_counts.csv", "test": EDGES_DIR / "final_test_counts.csv"},
        "predicted": "predicted",
        "boxes": {"dev": EDGES_DIR / "development_boxes.csv", "test": EDGES_DIR / "final_test_boxes.csv"},
    },
    {
        "name": "Haar cascade",
        "family": "Classical: detector",
        "counts": {"dev": HAAR_DIR / "selected_development_counts.csv", "test": HAAR_DIR / "final_test_counts.csv"},
        "predicted": "predicted",
        "boxes": {"dev": HAAR_DIR / "selected_development_detections.csv", "test": HAAR_DIR / "final_test_detections.csv"},
    },
    {
        "name": "YOLO26n",
        "family": "Deep learning (benchmark)",
        "counts": {"dev": YOLO_DIR / "selected_development_counts.csv", "test": YOLO_DIR / "final_test_counts.csv"},
        "predicted": "predicted",
        "boxes": {"dev": YOLO_DIR / "selected_development_detections.csv", "test": YOLO_DIR / "final_test_detections.csv"},
    },
]

# Columns that teammates' CSVs use for the true count, checked against mall_gt.mat.
TRUTH_COLUMNS = ("true", "ground_truth")


def count_metrics(predicted, true):
    """MAE, MSE, RMSE and bias of predicted vs true counts."""
    predicted = np.asarray(predicted, dtype=float)
    true = np.asarray(true, dtype=float)
    error = predicted - true
    return {
        "frames": int(len(error)),
        "MAE": float(np.mean(np.abs(error))) if len(error) else np.nan,
        "MSE": float(np.mean(error ** 2)) if len(error) else np.nan,
        "RMSE": float(np.sqrt(np.mean(error ** 2))) if len(error) else np.nan,
        "bias": float(np.mean(error)) if len(error) else np.nan,
        "mean_predicted": float(np.mean(predicted)) if len(error) else np.nan,
        "mean_true": float(np.mean(true)) if len(error) else np.nan,
    }


def load_counts(method, split, frames):
    """Return a DataFrame (frame, predicted, csv_true) for one method, or None."""
    path = method["counts"].get(split)
    if path is None or not Path(path).is_file():
        return None
    table = pd.read_csv(path)
    for column, value in method.get("filter", {}).items():
        table = table[table[column] == value]
    table = table[table["frame"].isin(frames)]
    if table["frame"].duplicated().any():
        raise ValueError(f"{method['name']}: duplicate frames in {path}")
    out = table[["frame"]].copy()
    out["predicted"] = table[method["predicted"]].astype(int)
    truth_column = next((c for c in TRUTH_COLUMNS if c in table.columns), None)
    out["csv_true"] = table[truth_column].astype(int) if truth_column else np.nan
    return out.sort_values("frame").reset_index(drop=True)


def load_boxes(method, split, frames):
    """Return {frame: (N, 4) xyxy array} for one method, or None."""
    path = method.get("boxes", {}).get(split)
    if path is None or not Path(path).is_file():
        return None
    table = pd.read_csv(path)
    table = table[table["frame"].isin(frames)]
    grouped = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in table.groupby("frame")}
    return {f: grouped.get(f, np.empty((0, 4))) for f in frames}


def load_all_heads(frames):
    """Ground-truth head dots per frame, or None if the dataset is absent."""
    if not ground_truth_available():
        return None
    allowed = (frames[0], frames[-1])
    return {f: load_heads(f, allowed) for f in frames}


def filter_roi(boxes, heads):
    """Keep heads inside the ROI mask and boxes whose estimated head point is inside it."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    heads = np.asarray(heads, dtype=float).reshape(-1, 2)
    return boxes[inside_roi(box_head_points(boxes))], heads[inside_roi(heads)]


# Distance zones by the image row of the head: far people are high in the image and
# small. With these limits the development heads split about 40% far, 20% middle and
# 40% near (far people are packed into few image rows).
ZONES = (("far", 0, 110), ("middle", 110, 230), ("near", 230, 10_000))


def zone_index(y):
    """Zone number (0 far, 1 middle, 2 near) for an array of image rows."""
    y = np.asarray(y, dtype=float)
    return np.select([y < ZONES[0][2], y < ZONES[1][2]], [0, 1], 2)


def zone_breakdown(name, boxes, heads, frames, upper_fraction=None):
    """Precision, recall and count error per distance zone for one box method.

    Matching is done on the whole frame (the shared rule); a box belongs to the zone
    of its estimated head point and a head to the zone of its dot.
    """
    totals = {z: dict(boxes=0, heads=0, tp_boxes=0, tp_heads=0) for z in range(3)}
    errors = {z: [] for z in range(3)}
    for f in frames:
        b, h = boxes[f], heads[f]
        pairs = match(b, h, upper_fraction)["pairs"]
        bz = zone_index(box_head_points(b)[:, 1]) if len(b) else np.empty(0, int)
        hz = zone_index(h[:, 1]) if len(h) else np.empty(0, int)
        matched_boxes = np.zeros(len(b), bool)
        matched_heads = np.zeros(len(h), bool)
        for bi, hi in pairs:
            matched_boxes[bi] = matched_heads[hi] = True
        for z in range(3):
            t = totals[z]
            t["boxes"] += int((bz == z).sum())
            t["heads"] += int((hz == z).sum())
            t["tp_boxes"] += int((matched_boxes & (bz == z)).sum())
            t["tp_heads"] += int((matched_heads & (hz == z)).sum())
            errors[z].append(int((bz == z).sum()) - int((hz == z).sum()))
    rows = []
    for z, (zone, low, high) in enumerate(ZONES):
        t, e = totals[z], np.asarray(errors[z], float)
        rows.append({
            "method": name, "zone": zone,
            "image_rows": f"y < {high}" if low == 0 else (f"{low} <= y < {high}" if high < 10_000 else f"y >= {low}"),
            "true_people": t["heads"], "detections": t["boxes"],
            "precision": t["tp_boxes"] / t["boxes"] if t["boxes"] else np.nan,
            "recall": t["tp_heads"] / t["heads"] if t["heads"] else np.nan,
            "MAE": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
        })
    return rows


def box_summary(name, roi, boxes, heads, frames, upper_fraction=None):
    """Count error and detection scores of one box method over the frames."""
    rows = [evaluate_frame(boxes[f], heads[f], upper_fraction) for f in frames]
    table = pd.DataFrame(rows)
    tp, fp, fn = (int(table[k].sum()) for k in ("TP", "FP", "FN"))
    return {"method": name, "ROI": roi,
            **count_metrics(table["predicted"], table["ground_truth"]),
            "TP": tp, "FP": fp, "FN": fn, **detection_scores(tp, fp, fn)}


def evaluate(split="dev", unlock_test=False, upper_fraction=None, output=None, roi=False):
    frames = frame_range(split, unlock_test)
    output = Path(output or OUTPUTS / "p4_outputs" / "evaluation" / (f"{split}_roi" if roi else split))
    output.mkdir(parents=True, exist_ok=True)

    heads = load_all_heads(frames)
    if heads is None:
        print("mall_gt.mat not found: using the true counts stored in each method's CSV; "
              "precision/recall skipped.")
        if roi:
            raise FileNotFoundError("--roi needs mall_gt.mat. Run download_dataset.py.")
    gt = {f: len(h) for f, h in heads.items()} if heads is not None else None

    per_frame, count_rows, crowd_rows, detection_rows, notes = [], [], [], [], []
    roi_rows, zone_rows = [], []

    for method in METHODS:
        counts = load_counts(method, split, frames)
        if counts is None:
            notes.append(f"{method['name']}: no results exported yet")
            continue
        boxes = load_boxes(method, split, frames)
        method_heads = heads

        if roi:
            # Only methods with boxes can be limited to the ROI.
            if boxes is None:
                notes.append(f"{method['name']}: count-only, cannot be limited to the ROI (skipped)")
                continue
            method_heads = {}
            for f in frames:
                boxes[f], method_heads[f] = filter_roi(boxes[f], heads[f])
            counts = counts[counts["frame"].isin(frames)].copy()
            counts["predicted"] = counts["frame"].map(lambda f: len(boxes[f]))
            counts["true"] = counts["frame"].map(lambda f: len(method_heads[f]))
        elif gt is not None:
            # The true count comes from mall_gt.mat when available, else from the CSV.
            counts["true"] = counts["frame"].map(gt)
            known = counts["csv_true"].notna()
            mismatched = (counts.loc[known, "csv_true"] != counts.loc[known, "true"]).sum()
            if mismatched:
                notes.append(f"{method['name']}: {mismatched} frames where the CSV's true count "
                             "differs from mall_gt.mat")
        else:
            counts["true"] = counts["csv_true"]
        if counts["true"].isna().any():
            notes.append(f"{method['name']}: skipped, no true counts available")
            continue

        missing = sorted(set(frames) - set(counts["frame"]))
        if missing:
            notes.append(f"{method['name']}: {len(missing)} of {len(frames)} frames missing")

        counts["method"] = method["name"]
        counts["error"] = counts["predicted"] - counts["true"]
        counts["crowd"] = counts["true"].map(crowd_level)

        # Detection quality from the shared matching function.
        if boxes is not None and method_heads is not None:
            rows = [evaluate_frame(boxes[f], method_heads[f], upper_fraction) for f in counts["frame"]]
            matched = pd.DataFrame(rows)[["TP", "FP", "FN"]]
            counts[["TP", "FP", "FN"]] = matched.to_numpy()
            box_counts = pd.DataFrame(rows)["predicted"].to_numpy()
            if not roi and (box_counts != counts["predicted"].to_numpy()).any():
                notes.append(f"{method['name']}: box file and counts file disagree on some frames")
            totals = counts[["TP", "FP", "FN"]].sum()
            detection_rows.append({
                "method": method["name"],
                **{k: int(v) for k, v in totals.items()},
                **detection_scores(totals["TP"], totals["FP"], totals["FN"]),
            })
            if not roi:
                # Extra analyses for box methods: ROI off vs on, and distance zones.
                listed = list(counts["frame"])
                roi_rows.append(box_summary(method["name"], "off", boxes, heads, listed, upper_fraction))
                roi_boxes, roi_heads = {}, {}
                for f in listed:
                    roi_boxes[f], roi_heads[f] = filter_roi(boxes[f], heads[f])
                roi_rows.append(box_summary(method["name"], "on", roi_boxes, roi_heads, listed, upper_fraction))
                zone_rows += zone_breakdown(method["name"], boxes, heads, listed, upper_fraction)
        elif boxes is None:
            notes.append(f"{method['name']}: no boxes file, precision/recall not computed")
        else:
            notes.append(f"{method['name']}: boxes found, precision/recall needs mall_gt.mat")

        per_frame.append(counts.drop(columns="csv_true"))
        count_rows.append({"method": method["name"], "family": method["family"],
                           **count_metrics(counts["predicted"], counts["true"])})
        for level in ("quiet", "medium", "crowded"):
            part = counts[counts["crowd"] == level]
            crowd_rows.append({"method": method["name"], "crowd": level,
                               **count_metrics(part["predicted"], part["true"])})

    tables = {
        "count_metrics": pd.DataFrame(count_rows),
        "crowd_breakdown": pd.DataFrame(crowd_rows),
        "detection_metrics": pd.DataFrame(detection_rows),
        "per_frame": pd.concat(per_frame, ignore_index=True) if per_frame else pd.DataFrame(),
    }
    if not roi:
        tables["roi_comparison"] = pd.DataFrame(roi_rows)
        tables["zone_metrics"] = pd.DataFrame(zone_rows)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    write_markdown(tables, notes, split, output / "results_tables.md", roi)

    for note in notes:
        print("Note:", note)
    print(f"Wrote results to {output}")
    return tables, notes


def write_markdown(tables, notes, split, path, roi=False):
    """Write the report-ready tables as Markdown."""
    label = "development frames 401-800" if split == "dev" else "final test frames 801-2000"
    if roi:
        label += ", only inside the dataset's region of interest (ROI)"
    lines = [f"# Counting results ({label})", ""]

    def table_md(frame, columns, digits=2):
        if frame.empty:
            return ["_No methods available yet._", ""]
        shown = frame[columns].copy()
        for c in shown.select_dtypes("number").columns:
            if c not in ("frames", "TP", "FP", "FN", "true_people", "detections"):
                shown[c] = shown[c].round(digits)
        header = "| " + " | ".join(columns) + " |"
        rule = "|" + "|".join("---" for _ in columns) + "|"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]
        return [header, rule, *body, ""]

    lines += ["## Count error", ""]
    lines += table_md(tables["count_metrics"],
                      ["method", "frames", "MAE", "MSE", "RMSE", "bias", "mean_predicted", "mean_true"])
    lines += [f"## Quiet (<{QUIET_BELOW}) vs crowded (>{CROWDED_ABOVE}) frames", ""]
    crowd = tables["crowd_breakdown"]
    if not crowd.empty:
        wide = crowd.pivot(index="method", columns="crowd", values="MAE")
        wide = wide[[c for c in ("quiet", "medium", "crowded") if c in wide.columns]].reset_index()
        sizes = crowd.groupby("crowd")["frames"].max()
        wide.columns = ["method"] + [f"MAE {c} ({sizes[c]} frames)" for c in wide.columns[1:]]
        lines += table_md(wide, list(wide.columns))
    else:
        lines += ["_No methods available yet._", ""]
    lines += ["## Detection quality (one-to-one head-in-box matching)", ""]
    lines += table_md(tables["detection_metrics"], ["method", "TP", "FP", "FN", "precision", "recall", "F1"],
                      digits=3)
    if "roi_comparison" in tables:
        lines += ["## Region of interest (ROI) off vs on (box methods)", "",
                  "With the ROI on, only boxes whose head point lies inside the dataset's ROI mask are kept. "
                  "All annotated heads are already inside it, so the ROI only removes detections, such as "
                  "mannequins in the corner shop windows. Count-only methods (blobs) cannot be re-filtered.", ""]
        lines += table_md(tables["roi_comparison"],
                          ["method", "ROI", "MAE", "bias", "mean_predicted", "TP", "FP", "FN",
                           "precision", "recall", "F1"], digits=3)
    if "zone_metrics" in tables:
        lines += ["## Near / middle / far (box methods)", "",
                  "Zones by the image row of the head: far people are high in the image and small. "
                  "Matching is done on the whole frame; precision uses the boxes in a zone, recall the "
                  "annotated people in it. MAE is the per-frame count error inside the zone.", ""]
        lines += table_md(tables["zone_metrics"],
                          ["method", "zone", "image_rows", "true_people", "detections", "precision", "recall",
                           "MAE", "bias"], digits=3)
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--unlock-test", action="store_true",
                        help="Required for --split test (final run only).")
    parser.add_argument("--upper-fraction", type=float, default=None,
                        help="Stricter match: head must be in this top fraction of the box (e.g. 0.5).")
    parser.add_argument("--roi", action="store_true",
                        help="Evaluate only inside the dataset's ROI mask (box methods only); "
                             "writes to <split>_roi.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    evaluate(args.split, args.unlock_test, args.upper_fraction, args.output, args.roi)


if __name__ == "__main__":
    main()
