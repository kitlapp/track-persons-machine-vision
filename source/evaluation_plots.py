"""Report charts for the evaluation. Run after evaluate_methods:
    uv run --locked python -m source.evaluation_plots
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from source.head_box_matching import match
from source.evaluate_methods import METHODS
from source.evaluation_common import CROWDED_ABOVE, DATASET, OUTPUTS, QUIET_BELOW, frame_range, load_heads

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
TRUE_COLOUR = "black"


def method_colours(methods):
    return {m: COLOURS[i % len(COLOURS)] for i, m in enumerate(methods)}


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", path)


def counts_over_time(per_frame, colours, path):
    fig, ax = plt.subplots(figsize=(13, 5))
    first = per_frame[per_frame["method"] == per_frame["method"].iloc[0]].sort_values("frame")
    for method, part in per_frame.groupby("method", sort=False):
        part = part.sort_values("frame")
        ax.plot(part["frame"], part["predicted"], color=colours[method], lw=1.1, alpha=0.8, label=method)
    ax.plot(first["frame"], first["true"], color=TRUE_COLOUR, lw=2.4, label="True count (annotations)",
            zorder=5)
    ax.set_xlabel("Frame number")
    ax.set_ylabel("Number of people in the frame")
    ax.set_title("People counted in each frame: true count vs each method")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9, ncol=4, frameon=False)
    save(fig, path)


def mae_by_crowd(crowd, colours, path):
    levels = ["quiet", "medium", "crowded"]
    labels = {"quiet": f"Quiet\n(< {QUIET_BELOW} people)", "medium": f"Medium\n({QUIET_BELOW}-{CROWDED_ABOVE})",
              "crowded": f"Crowded\n(> {CROWDED_ABOVE} people)"}
    methods = list(dict.fromkeys(crowd["method"]))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, method in enumerate(methods):
        part = crowd[crowd["method"] == method].set_index("crowd").reindex(levels)
        x = np.arange(len(levels)) + (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(x, part["MAE"], width, color=colours[method], label=method)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    sizes = crowd.groupby("crowd")["frames"].max()
    ax.set_xticks(np.arange(len(levels)),
                  [f"{labels[l]}\n{int(sizes.get(l, 0))} frames" for l in levels])
    ax.set_ylabel("Mean absolute count error (people per frame)")
    ax.set_title("Counting error by how crowded the frame is (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9, ncol=3, frameon=False)
    save(fig, path)


def predicted_vs_true(per_frame, colours, path):
    methods = list(dict.fromkeys(per_frame["method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5), sharex=True, sharey=True,
                             squeeze=False)
    low = min(per_frame["true"].min(), per_frame["predicted"].min()) - 2
    high = max(per_frame["true"].max(), per_frame["predicted"].max()) + 2
    for ax, method in zip(axes[0], methods):
        part = per_frame[per_frame["method"] == method]
        ax.scatter(part["true"], part["predicted"], s=12, alpha=0.5, color=colours[method])
        ax.plot([low, high], [low, high], color="black", lw=1, ls="--", label="perfect count (y = x)")
        mae = np.mean(np.abs(part["predicted"] - part["true"]))
        ax.set_title(f"{method}\nMAE {mae:.2f}", fontsize=10)
        ax.set_xlabel("True count")
        ax.grid(alpha=0.3)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("Predicted count")
    fig.suptitle("Predicted vs true count, one dot per frame (dashed line = perfect count, dots below it = people missed)",
                 fontsize=12)
    save(fig, path)


def error_histogram(per_frame, colours, path):
    methods = list(dict.fromkeys(per_frame["method"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.5), sharex=True, sharey=True,
                             squeeze=False)
    low, high = int(per_frame["error"].min()) - 1, int(per_frame["error"].max()) + 1
    bins = np.arange(low, high + 1) - 0.5
    for ax, method in zip(axes[0], methods):
        error = per_frame.loc[per_frame["method"] == method, "error"]
        ax.hist(error, bins=bins, color=colours[method], alpha=0.85)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.axvline(error.mean(), color="red", lw=1.5)
        ax.set_title(f"{method}\naverage error (bias) {error.mean():+.2f}", fontsize=10)
        ax.set_xlabel("Count error per frame (predicted - true)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Number of frames")
    fig.suptitle("How big the counting errors are (dashed = no error, red = average error): left of 0 = people missed, right = too many",
                 fontsize=12, y=1.04)
    save(fig, path)


def zones_chart(zones, path):
    if zones.empty:
        return
    order = ["far", "middle", "near"]
    methods = list(dict.fromkeys(zones["method"]))
    first = zones[zones["method"] == methods[0]].set_index("zone").reindex(order)
    names = [f"{z.capitalize()}\n({r})\n{int(n)} people" for z, r, n in
             zip(order, first["image_rows"], first["true_people"])]
    x = np.arange(len(order))
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, method in enumerate(methods):
        part = zones[zones["method"] == method].set_index("zone").reindex(order)
        offset = (i - (len(methods) - 1) / 2) * width
        for ax, column in zip(axes, ["recall", "precision"]):
            bars = ax.bar(x + offset, part[column], width, color=COLOURS[i % len(COLOURS)], label=method)
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
    for ax, title in zip(axes, ["Recall: share of people found", "Precision: share of boxes that are real people"]):
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Share (1 = perfect)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), frameon=False, fontsize=10)
    fig.suptitle("Detection by distance from the camera (far people are high in the image and small)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, path)


# error gallery

def _distance_to_box(point, box):
    dx = max(box[0] - point[0], 0, point[0] - box[2])
    dy = max(box[1] - point[1], 0, point[1] - box[3])
    return float(np.hypot(dx, dy))


ERROR_KINDS = [
    ("mannequin_left", "False positive: mannequin in the left shop window", 140),
    ("mannequin_right", "False positive: right shop window\n(mannequin / reflection)", 120),
    ("hidden", "Missed: person partly hidden behind the planter", 120),
    ("far", "Missed: far-away person seen through the palm leaves", 90),
    ("near_miss", "Found, but the head dot is just above the box\n(scored as one false positive + one miss)", 120),
    ("merged", "Missed: two people close together, one box", 110),
]


def find_error_candidates(detections, frames):
    """Scan frames and collect candidate examples for each error kind."""
    allowed = (frames[0], frames[-1])
    by_frame = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in detections.groupby("frame")}
    found = {kind: [] for kind, _, _ in ERROR_KINDS}
    for f in frames:
        boxes = by_frame.get(f, np.empty((0, 4)))
        heads = load_heads(f, allowed)
        pairs = match(boxes, heads)["pairs"]
        used_b = {b for b, _ in pairs}
        used_h = {h for _, h in pairs}
        fp = [i for i in range(len(boxes)) if i not in used_b]
        fn = [i for i in range(len(heads)) if i not in used_h]

        def clutter(x, y, radius):
            near_boxes = sum(_distance_to_box((x, y), b) < radius for b in boxes)
            near_heads = int(np.sum(np.hypot(heads[:, 0] - x, heads[:, 1] - y) < radius)) if len(heads) else 0
            return near_boxes + near_heads

        for i in fp:
            b = boxes[i]
            hx, hy = (b[0] + b[2]) / 2, b[1] + 0.2 * (b[3] - b[1])
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            head_near = min((_distance_to_box(heads[j], b) for j in range(len(heads))), default=1e9)
            if head_near > 25 and hx < 60 and 120 < hy < 300:
                found["mannequin_left"].append((clutter(cx, cy, 60), f, cx, cy))
            if head_near > 25 and hx > 540 and hy < 120:
                found["mannequin_right"].append((clutter(cx, cy, 50), f, cx, cy))
            for j in fn:
                hx_, hy_ = heads[j]
                above = b[0] <= hx_ <= b[2] and 0 < b[1] - hy_ < 6
                if above and b[3] > 200:
                    found["near_miss"].append((clutter(cx, cy, 50), f, hx_, hy_ + 45))
        for j in fn:
            x, y = heads[j]
            box_near = min((_distance_to_box((x, y), b) for b in boxes), default=1e9)
            if box_near > 20 and 285 < x < 390 and 190 < y < 270:
                found["hidden"].append((clutter(x, y, 50), f, x, y + 20))
            if box_near > 15 and y < 70 and 150 < x < 500:
                found["far"].append((clutter(x, y, 35), f, x, y + 10))
            # missed head inside a box matched to someone else
            holders = [b for b in used_b if _distance_to_box((x, y), boxes[b]) == 0]
            if holders and y > 200:
                b = boxes[holders[0]]
                found["merged"].append((clutter(x, y, 50), f, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return found, by_frame


def error_examples(detections, frames, path):
    """One crop per kind of YOLO error, with the error highlighted."""
    allowed = (frames[0], frames[-1])
    found, by_frame = find_error_candidates(detections, frames)
    chosen = []
    for kind, caption, size in ERROR_KINDS:
        if found[kind]:
            # least cluttered example
            chosen.append((min(found[kind]), caption, size))

    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, ((_, f, cx, cy), caption, size) in zip(axes.ravel(), chosen):
        image = cv2.cvtColor(cv2.imread(str(DATASET / "frames" / f"seq_{f:06d}.jpg")), cv2.COLOR_BGR2RGB)
        boxes = by_frame.get(f, np.empty((0, 4)))
        heads = load_heads(f, allowed)
        pairs = match(boxes, heads)["pairs"]
        used_b = {b for b, _ in pairs}
        used_h = {h for _, h in pairs}
        ax.imshow(image, interpolation="lanczos")
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            wrong = i not in used_b
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       ec="red" if wrong else "white", lw=2.5 if wrong else 1.2,
                                       ls="-" if wrong else "--"))
        for j, (x, y) in enumerate(heads):
            missed = j not in used_h
            ax.scatter([x], [y], s=90 if missed else 25, c="lime" if missed else "white",
                       edgecolors="black", lw=1)
        half = size / 2
        x0 = float(np.clip(cx - half, 0, 640 - size))
        y0 = float(np.clip(cy - half, 16, 480 - size))
        ax.set_xlim(x0, x0 + size)
        ax.set_ylim(y0 + size, y0)
        ax.set_title(f"{caption}\n(frame {f})", fontsize=10)
    label = (f"development frames {frames[0]}-{frames[-1]}" if frames[0] < 801
             else f"test frames {frames[0]}-{frames[-1]}")
    fig.suptitle(f"Typical YOLO errors on the {label}\n"
                 "Red box = YOLO box matched to no annotated person (false positive).  "
                 "Big green dot = annotated person with no YOLO box (missed).\n"
                 "Dashed white boxes and small white dots = correct matches.", fontsize=12)
    fig.tight_layout()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--input", default=None, help="Folder with evaluate.py's CSVs.")
    args = parser.parse_args()

    frames = frame_range(args.split, args.unlock_test)
    folder = Path(args.input or OUTPUTS / "evaluation_and_heatmaps" / "evaluation" / args.split)
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    per_frame = pd.read_csv(folder / "per_frame.csv")
    crowd = pd.read_csv(folder / "crowd_breakdown.csv")
    colours = method_colours(list(dict.fromkeys(per_frame["method"])))
    counts_over_time(per_frame, colours, figures / "counts_over_time.png")
    mae_by_crowd(crowd, colours, figures / "mae_by_crowd.png")
    predicted_vs_true(per_frame, colours, figures / "predicted_vs_true.png")
    error_histogram(per_frame, colours, figures / "error_histogram.png")
    zones_file = folder / "zone_metrics.csv"
    if zones_file.is_file():
        zones_chart(pd.read_csv(zones_file), figures / "zones.png")

    yolo = next(m["boxes"][args.split] for m in METHODS if m["name"].startswith("YOLO"))
    if yolo.is_file() and (DATASET / "frames").is_dir():
        detections = pd.read_csv(yolo)
        detections = detections[detections["frame"].isin(frames)]
        error_examples(detections, frames, figures / "error_examples.png")


if __name__ == "__main__":
    main()
