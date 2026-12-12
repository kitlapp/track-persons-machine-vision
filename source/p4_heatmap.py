"""Perspective warp and occupancy heatmaps: ground truth vs YOLO.

Steps
1. Pick four floor points in the camera image that form a rectangle on the real
   floor (for example corners of floor tiles or the walkway), in the order
   top-left, top-right, bottom-right, bottom-left. They are stored in
   ``outputs/p4_outputs/heatmap/floor_points.json``. Run with ``--pick`` to click them on
   the median background frame.
2. ``cv2.getPerspectiveTransform`` maps those points to a rectangle (bird's-eye
   view); ``cv2.warpPerspective`` warps the background frame with it.
3. True heatmap: every ground-truth head dot of every frame is warped and added
   to a grid, then smoothed with a Gaussian.
   YOLO heatmap: the same with YOLO's estimated head point (near the top of each
   box). A second YOLO heatmap from the box feet (bottom-centre) is computed for
   comparison only.
4. The heatmaps are compared with Pearson and Spearman correlation, both on the
   smoothed grid and on coarse cells.
5. The same comparison is also made in the original camera image (annotated heads
   vs YOLO head points), which needs no floor-plane assumption.

Why head points: head dots are about 1.7 m above the floor, while feet are on it,
so a floor homography moves heads further "back" than feet. Using YOLO's head
point puts both heatmaps at the same height; the foot correlation shows how much
that offset matters (see head_vs_foot.png).

The default floor rectangle (floor_points.json) has all four corners inside the
camera frame, so the top-down view is easy to read, but it holds only about half
of the head dots. floor_points_wide.json covers ~95% with corners outside the
frame; use it with ``--floor-points``.

Outputs in outputs/p4_outputs/heatmap/<split>/:
    warp_explained.png      camera image -> top-down floor -> true and YOLO heatmaps
    heatmaps_floor_head.png true vs YOLO (heads) on the floor, and their difference
    heatmaps_camera.png     the same comparison in the camera image
    head_vs_foot.png        one frame: why head points and not feet
    correlation_head.csv, correlation_foot.csv, correlation_camera.csv
    floor_points.png, background_warped.png

Run from the project root:

    uv run --locked python -m source.p4_heatmap --pick          # once, to choose floor points
    uv run --locked python -m source.p4_heatmap                 # development frames 401-800
"""

import argparse
import json
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from source.p4_common import DATASET, OUTPUTS, frame_range, ground_truth_available, load_heads

OUTPUT = OUTPUTS / "p4_outputs" / "heatmap"
POINTS_FILE = OUTPUT / "floor_points.json"
YOLO_DETECTIONS = {
    "dev": OUTPUTS / "p2_yolo_outputs" / "selected_development_detections.csv",
    "test": OUTPUTS / "p2_yolo_outputs" / "final_test_detections.csv",
}

# Size of the bird's-eye floor plan in pixels (width, height). The aspect ratio
# should match the real rectangle chosen on the floor; set it in floor_points.json.
DEFAULT_FLOOR_SIZE = (400, 600)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def floor_homography(image_points, floor_size):
    """Homography from four image points (TL, TR, BR, BL) to a floor rectangle."""
    width, height = floor_size
    source = np.asarray(image_points, dtype=np.float32).reshape(4, 2)
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.getPerspectiveTransform(source, target)


def warp_points(points, homography):
    """Apply a homography to an (N, 2) array of image points."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def warp_image(image, homography, floor_size):
    """Bird's-eye view of an image."""
    return cv2.warpPerspective(image, homography, tuple(floor_size))


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

def accumulate(points, size, sigma=8.0):
    """Count points per pixel on a (width, height) grid and smooth with a Gaussian.

    Points outside the grid are ignored. Returns (smoothed, raw_counts, n_inside).
    """
    width, height = size
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x = np.round(points[:, 0]).astype(int)
    y = np.round(points[:, 1]).astype(int)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    raw = np.zeros((height, width), dtype=np.float64)
    np.add.at(raw, (y[inside], x[inside]), 1.0)
    smoothed = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma) if sigma > 0 else raw.copy()
    return smoothed, raw, int(inside.sum())


def coarse(raw, cell=20):
    """Sum a count grid into cell x cell blocks (drops the ragged edge)."""
    h, w = raw.shape
    h2, w2 = h - h % cell, w - w % cell
    return raw[:h2, :w2].reshape(h2 // cell, cell, w2 // cell, cell).sum(axis=(1, 3))


def compare(a, b):
    """Pearson and Spearman correlation between two maps of the same shape."""
    a, b = np.ravel(a), np.ravel(b)
    return {
        "pearson": float(pearsonr(a, b).statistic),
        "spearman": float(spearmanr(a, b).statistic),
    }


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def truth_points(frames):
    """All ground-truth head dots of the given frames, as one (N, 2) array."""
    allowed = (frames[0], frames[-1])
    return np.vstack([load_heads(f, allowed) for f in frames])


def yolo_points(split, frames, point="foot", head_offset=0.1):
    """YOLO detection points: box foot (bottom-centre) or estimated head (near the top)."""
    table = pd.read_csv(YOLO_DETECTIONS[split])
    table = table[table["frame"].isin(frames)]
    if point == "foot":
        return table[["foot_x", "foot_y"]].to_numpy(float)
    x = (table["x1"] + table["x2"]) / 2
    y = table["y1"] + head_offset * (table["y2"] - table["y1"])
    return np.column_stack([x, y]).astype(float)


# Rough person size for masking people out of the background: a standing person is
# about 0.27 * (y - horizon) pixels tall, with the horizon at y = -141.6 (fitted on
# YOLO boxes; the horizon comes from the dataset's perspective map).
HORIZON_Y = -141.6
PERSON_HEIGHT_PER_ROW = 0.27
BACKGROUND_FRAMES = (1, 800)  # never the locked test frames


def people_mask(heads, shape):
    """Boolean mask covering each annotated person (a box below their head dot)."""
    mask = np.zeros(shape[:2], dtype=bool)
    for x, y in np.asarray(heads, dtype=float).reshape(-1, 2):
        size = PERSON_HEIGHT_PER_ROW * (y - HORIZON_Y)
        x0, x1 = int(x - 0.35 * size), int(np.ceil(x + 0.35 * size))
        y0, y1 = int(y - 0.2 * size), int(np.ceil(y + 1.05 * size))
        mask[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return mask


def background_image(step=4):
    """An empty-mall picture used behind the heatmaps.

    A plain median over time keeps anyone who stands still for more than half the
    frames (the kiosk attendant left of the kiosk shows up as a ghost in the median
    of frames 1-400). Here each frame's annotated people are masked out first, and
    the median is taken per pixel over frames 1-800 (every ``step``-th) where that
    pixel was not covered by a person. Used only for figures, not for any metric.
    """
    first, last = BACKGROUND_FRAMES
    numbers = list(range(first, last + 1, step))
    frames = [cv2.imread(str(DATASET / "frames" / f"seq_{n:06d}.jpg")) for n in numbers]
    if any(f is None for f in frames):
        return None
    stack = np.stack(frames)
    if not ground_truth_available():
        return np.median(stack, axis=0).astype(np.uint8)
    masks = np.stack([people_mask(load_heads(n, BACKGROUND_FRAMES), stack.shape[1:]) for n in numbers])
    plain = np.median(stack, axis=0)
    out = np.empty(stack.shape[1:], dtype=np.uint8)
    for c in range(3):
        channel = stack[..., c].astype(np.float32)
        channel[masks] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                clean = np.nanmedian(channel, axis=0)
        out[..., c] = np.where(np.isnan(clean), plain[..., c], clean).astype(np.uint8)
    return out


def load_floor_points(path=None):
    path = Path(path or POINTS_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run with --pick first.")
    data = json.loads(path.read_text())
    return data["image_points"], tuple(data.get("floor_size", DEFAULT_FLOOR_SIZE))


def pick_floor_points(image, floor_size=DEFAULT_FLOOR_SIZE):
    """Click four floor points (TL, TR, BR, BL) on the image; saves floor_points.json."""
    clicked = []
    shown = image.copy()
    labels = ["TL", "TR", "BR", "BL"]

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append([int(x), int(y)])
            cv2.circle(shown, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(shown, labels[len(clicked) - 1], (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    window = "Click floor points: TL, TR, BR, BL (Esc to cancel)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_click)
    while len(clicked) < 4:
        cv2.imshow(window, shown)
        if cv2.waitKey(20) == 27:
            break
    cv2.destroyAllWindows()
    if len(clicked) != 4:
        raise RuntimeError("Four points are needed.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    POINTS_FILE.write_text(json.dumps(
        {"image_points": clicked, "floor_size": list(floor_size),
         "order": "top-left, top-right, bottom-right, bottom-left"}, indent=2))
    print("Saved", POINTS_FILE)
    return clicked


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Floor-level landmarks in the camera image, drawn in both views so the eye can
# link the camera image to the top-down floor. Each is an ellipse
# ((centre x, centre y), (full width, full height), angle) on the floor.
LANDMARKS = {
    "large floor circle": ((309.7, 308.4), (442.0, 139.8), -0.94),
    "planter + round bench": ((324.0, 285.0), (132.0, 70.0), 0.0),
}
LANDMARK_COLOURS = {"large floor circle": "deepskyblue", "planter + round bench": "lime"}
CORNER_LABELS = ["TL", "TR", "BR", "BL"]

POINT_LABEL = {
    "foot": "Where YOLO found people (box feet)",
    "head": "Where YOLO found people (estimated heads)",
}
TRUE_LABEL = "Where people really were (annotated heads)"
DIFF_LABEL = "Difference: red = YOLO too many, blue = YOLO missed"


def ellipse_points(ellipse, n=120):
    """Points on an image ellipse ((cx, cy), (width, height), angle in degrees)."""
    (cx, cy), (w, h), angle = ellipse
    t = np.linspace(0, 2 * np.pi, n)
    a = np.radians(angle)
    x, y = w / 2 * np.cos(t), h / 2 * np.sin(t)
    return np.column_stack([cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a)])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _grey(image):
    """Grey version of a BGR image for a background; pure black (no data) becomes light grey."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float) / 255
    grey = np.where(grey == 0, 0.92, 0.25 + 0.6 * grey)
    return np.dstack([grey] * 3)


def _overlay(values, cmap, norm, strength):
    plt = _plt()
    rgba = plt.get_cmap(cmap)(norm(values))
    rgba[..., 3] = np.clip(strength, 0, 1) * 0.9
    return rgba


def _draw_frame(ax, corners, landmarks, label_landmarks=True):
    """Draw the floor rectangle (red, with corner labels) and the landmarks on an axis."""
    quad = np.vstack([corners, corners[:1]])
    ax.plot(quad[:, 0], quad[:, 1], color="red", lw=1.5)
    for (x, y), label in zip(corners, CORNER_LABELS):
        ax.text(x, y, label, color="white", fontsize=8, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.2", facecolor="red", lw=0))
    for name, pts in landmarks.items():
        ax.plot(pts[:, 0], pts[:, 1], color=LANDMARK_COLOURS[name], lw=1.8,
                label=name if label_landmarks else None)


def plot_comparison(true_map, yolo_map, background, title, yolo_label, path,
                    crop=None, figsize=(16, 5.6), ends=None, wrap=None, marks=None):
    """Three panels on the background: true density, YOLO density and their difference.

    Both densities are divided by the peak of the true map, so the colour scale
    reads "1 = busiest spot in the ground truth" in both panels and the
    difference is in the same unit. A square-root colour scale keeps the quieter
    walkway visible next to the few busy spots.
    """
    plt = _plt()
    from matplotlib.colors import PowerNorm, TwoSlopeNorm

    scale = true_map.max() or 1.0
    true_rel, yolo_rel = true_map / scale, yolo_map / scale
    diff = yolo_rel - true_rel
    if crop is not None:
        x0, x1, y0, y1 = crop
        true_rel, yolo_rel, diff = (m[y0:y1, x0:x1] for m in (true_rel, yolo_rel, diff))
        background = background[y0:y1, x0:x1] if background is not None else None
    base = _grey(background) if background is not None else np.full(true_rel.shape + (3,), 0.9)

    density_norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    limit = max(np.abs(diff).max(), 1e-9)
    diff_norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    panels = [
        (true_rel, "inferno", density_norm, np.sqrt(np.clip(true_rel, 0, 1)) * 1.6, TRUE_LABEL,
         "relative density (1 = busiest true spot)"),
        (yolo_rel, "inferno", density_norm, np.sqrt(np.clip(yolo_rel, 0, 1)) * 1.6, yolo_label,
         "relative density (1 = busiest true spot)"),
        (diff, "coolwarm", diff_norm, np.sqrt(np.abs(diff) / limit) * 1.6, DIFF_LABEL,
         "YOLO minus true (relative density)"),
    ]
    for ax, (values, cmap, norm, strength, name, unit) in zip(axes, panels):
        ax.imshow(base)
        ax.imshow(_overlay(values, cmap, norm, strength))
        for lname, pts in (marks or {}).items():
            ax.plot(pts[:, 0], pts[:, 1], color=LANDMARK_COLOURS[lname], lw=1.2, alpha=0.8,
                    label=lname if ax is axes[0] else None)
        ax.set_xlim(-0.5, base.shape[1] - 0.5)
        ax.set_ylim(base.shape[0] - 0.5, -0.5)
        ax.set_title("\n".join(textwrap.wrap(name, wrap)) if wrap else name, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        if ends:
            ax.text(0.5, 0.995, ends[0], transform=ax.transAxes, ha="center", va="top", fontsize=8,
                    color="white", bbox=dict(facecolor="black", alpha=0.5, lw=0))
            ax.text(0.5, 0.005, ends[1], transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
                    color="white", bbox=dict(facecolor="black", alpha=0.5, lw=0))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.03)
        bar.set_label(unit, fontsize=9)
    if marks:
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 0.03), fontsize=8, framealpha=0.85)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_warp_explained(background, background_warp, image_points, floor_size, homography,
                        true_map, yolo_map, coverage, frames, path):
    """Step-by-step figure: camera image -> top-down floor -> true and YOLO heatmaps on it."""
    plt = _plt()
    from matplotlib.colors import PowerNorm

    width, height = floor_size
    corners_img = np.float32(image_points)
    corners_floor = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    marks_img = {name: ellipse_points(e) for name, e in LANDMARKS.items()}
    marks_floor = {name: warp_points(p, homography) for name, p in marks_img.items()}

    scale = true_map.max() or 1.0
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    cam_ratio = background.shape[1] / (background.shape[0] - 16)
    plan_ratio = width / height
    fig = plt.figure(figsize=(19, 10), layout="constrained")
    grid = fig.add_gridspec(1, 5, width_ratios=[cam_ratio, plan_ratio, plan_ratio, plan_ratio, 0.04])
    axes = [fig.add_subplot(grid[0, k]) for k in range(4)]
    colorbar_axis = fig.add_subplot(grid[0, 4])

    def wrap(text, n):
        return "\n".join(textwrap.wrap(text, n))

    ax = axes[0]
    ax.imshow(cv2.cvtColor(background, cv2.COLOR_BGR2RGB))
    _draw_frame(ax, corners_img, marks_img)
    ax.set_ylim(background.shape[0], 16)
    ax.set_title(wrap("1. The camera image. The red frame marks a rectangle on the real floor; "
                      "seen in perspective it looks like a trapezoid.", 60), fontsize=11)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.85)

    ax = axes[1]
    ax.imshow(cv2.cvtColor(background_warp, cv2.COLOR_BGR2RGB))
    _draw_frame(ax, corners_floor, marks_floor)
    ax.set_title(wrap("2. The same floor seen from above. The frame is a rectangle again and "
                      "the floor circle is round.", 24), fontsize=11)
    ax.set_xlabel(wrap("Tall things (palm, kiosk) look stretched: only the floor is flattened correctly.", 26),
                  fontsize=9)

    for ax, values, name in ((axes[2], true_map, "3. Where people really were (annotated heads)"),
                             (axes[3], yolo_map, "4. Where YOLO found people (estimated heads)")):
        rel = values / scale
        ax.imshow(_grey(background_warp))
        ax.imshow(_overlay(rel, "inferno", norm, np.sqrt(np.clip(rel, 0, 1)) * 1.6))
        for lname, pts in marks_floor.items():
            ax.plot(pts[:, 0], pts[:, 1], color=LANDMARK_COLOURS[lname], lw=1.2, alpha=0.8)
        ax.set_title(wrap(name, 24), fontsize=11)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="inferno"), cax=colorbar_axis)
    bar.set_label("relative density (1 = busiest true spot)", fontsize=9)

    for ax in axes[1:]:
        ax.text(0.5, 0.995, "far end", transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color="white", bbox=dict(facecolor="black", alpha=0.5, lw=0))
        ax.text(0.5, 0.005, "camera side", transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
                color="white", bbox=dict(facecolor="black", alpha=0.5, lw=0))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"From the camera image to a top-down floor map, frames {frames[0]}-{frames[-1]}\n"
                 f"{coverage:.0%} of the annotated heads are inside the red rectangle; "
                 f"heads outside it are left out of panels 3 and 4.", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_head_vs_foot(frame, split, homography, floor_size, image_points, path):
    """One frame: true heads, YOLO heads and YOLO feet in the camera image and on the floor."""
    plt = _plt()
    image = cv2.imread(str(DATASET / "frames" / f"seq_{frame:06d}.jpg"))
    if image is None:
        return
    heads = load_heads(frame)
    table = pd.read_csv(YOLO_DETECTIONS[split])
    table = table[table["frame"] == frame]
    yolo_head = np.column_stack([(table["x1"] + table["x2"]) / 2,
                                 table["y1"] + 0.1 * (table["y2"] - table["y1"])]).astype(float)
    yolo_foot = table[["foot_x", "foot_y"]].to_numpy(float)
    width, height = floor_size
    warped = warp_image(image, homography, floor_size)

    # Floor panel: only the half nearest the camera, where most people of a frame are.
    top = int(height * 0.45)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), layout="constrained",
                             gridspec_kw={"width_ratios": [image.shape[1] / (image.shape[0] - 16),
                                                           width / (height - top)]})
    views = [
        (axes[0], cv2.cvtColor(image, cv2.COLOR_BGR2RGB), lambda p: p, np.float32(image_points),
         f"Camera image, frame {frame}"),
        (axes[1], cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), lambda p: warp_points(p, homography),
         np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]),
         "Same frame on the top-down floor\n(half nearest the camera)"),
    ]
    for ax, img, move, corners, title in views:
        ax.imshow(img)
        quad = np.vstack([corners, corners[:1]])
        ax.plot(quad[:, 0], quad[:, 1], color="red", lw=1)
        h_pts, f_pts, t_pts = move(yolo_head), move(yolo_foot), move(heads)
        for (hx, hy), (fx, fy) in zip(h_pts, f_pts):
            ax.plot([hx, fx], [hy, fy], color="white", lw=0.8, alpha=0.8)
        ax.scatter(t_pts[:, 0], t_pts[:, 1], s=28, c="lime", edgecolors="black", lw=0.5,
                   label="annotated head (truth)", zorder=3)
        ax.scatter(h_pts[:, 0], h_pts[:, 1], s=22, c="orange", edgecolors="black", lw=0.5,
                   label="YOLO head (top of box)", zorder=3)
        ax.scatter(f_pts[:, 0], f_pts[:, 1], s=22, c="dodgerblue", edgecolors="black", lw=0.5,
                   label="YOLO feet (bottom of box)", zorder=3)
        ax.set_xlim(-0.5, img.shape[1] - 0.5)
        ax.set_ylim(img.shape[0] - 0.5, 16 if ax is axes[0] else top)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=11)
    axes[0].legend(loc="lower left", fontsize=10, framealpha=0.9)
    axes[1].text(0.5, 0.005, "camera side", transform=axes[1].transAxes, ha="center", va="bottom",
                 fontsize=8, color="white", bbox=dict(facecolor="black", alpha=0.5, lw=0))
    fig.suptitle("Why the floor maps use head points, not feet", fontsize=14)
    fig.supxlabel("A head is about 1.7 m above the floor. After the top-down warp, each person's head (orange) "
                  "therefore lands further from the camera\nthan the same person's feet (blue). The annotations "
                  "are heads (green), so they line up with the orange points, not the blue ones.\n"
                  "White lines join the head and feet of one YOLO box.", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_floor_points(background, image_points, background_warp, output):
    """The chosen floor rectangle on the camera image, and the warped background."""
    shown = background.copy()
    quad = np.int32(image_points).reshape(-1, 1, 2)
    cv2.polylines(shown, [quad], True, (0, 0, 255), 2)
    for (x, y), label in zip(image_points, CORNER_LABELS):
        # Corners may lie outside the frame; keep their labels visible at the edge.
        x, y = int(np.clip(x, 5, shown.shape[1] - 30)), int(np.clip(y, 15, shown.shape[0] - 5))
        cv2.putText(shown, label, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(output / "floor_points.png"), shown)
    if background_warp is not None:
        cv2.imwrite(str(output / "background_warped.png"), background_warp)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def correlation_table(true_map, yolo_map, true_raw, yolo_raw, sigma, cell):
    return pd.DataFrame([
        {"comparison": f"smoothed grid (sigma={sigma})", **compare(true_map, yolo_map)},
        {"comparison": f"{cell}x{cell} px cells", **compare(coarse(true_raw, cell), coarse(yolo_raw, cell))},
    ])


def run_camera(split, frames, truth_img, output, background, sigma=6.0, cell=20):
    """Heatmaps in the original camera image: annotated heads vs YOLO head points.

    No floor plane is involved, so this comparison does not depend on the floor
    points; YOLO's estimated head point is used because the annotations are heads.
    """
    size = (640, 480)
    yolo_img = yolo_points(split, frames, "head")
    true_map, true_raw, true_in = accumulate(truth_img, size, sigma)
    yolo_map, yolo_raw, yolo_in = accumulate(yolo_img, size, sigma)
    results = correlation_table(true_map, yolo_map, true_raw, yolo_raw, sigma, cell)
    results["view"] = "camera image"
    results["yolo_point"] = "head"
    results["true_points"] = true_in
    results["yolo_points"] = yolo_in
    results.to_csv(output / "correlation_camera.csv", index=False)
    smooth = results.iloc[0]
    if background is not None:
        plot_comparison(
            true_map, yolo_map, background,
            f"Camera view, frames {frames[0]}-{frames[-1]}: {true_in} annotated heads vs {yolo_in} YOLO "
            f"detections  ·  Pearson {smooth['pearson']:.3f}, Spearman {smooth['spearman']:.3f}",
            POINT_LABEL["head"], output / "heatmaps_camera.png",
            crop=(0, size[0], 16, size[1]),  # skip the black timestamp strip at the top
            figsize=(18, 5.2))
    return results


def run(split="dev", unlock_test=False, sigma=8.0, cell=20, output=None, points_file=None,
        example_frame=None):
    frames = frame_range(split, unlock_test)
    output = Path(output or OUTPUT / split)
    output.mkdir(parents=True, exist_ok=True)

    image_points, floor_size = load_floor_points(points_file)
    homography = floor_homography(image_points, floor_size)

    if not ground_truth_available():
        raise FileNotFoundError("mall_gt.mat is needed for the true heatmap. Run download_dataset.py.")
    truth_img = truth_points(frames)
    truth = warp_points(truth_img, homography)
    true_map, true_raw, true_in = accumulate(truth, floor_size, sigma)
    np.save(output / "true_heatmap.npy", true_map)

    maps, tables = {}, []
    for point in ("head", "foot"):
        yolo = warp_points(yolo_points(split, frames, point), homography)
        yolo_map, yolo_raw, yolo_in = accumulate(yolo, floor_size, sigma)
        results = correlation_table(true_map, yolo_map, true_raw, yolo_raw, sigma, cell)
        results["yolo_point"] = point
        results["true_points_inside"] = true_in
        results["true_points_total"] = len(truth)
        results["yolo_points_inside"] = yolo_in
        results["yolo_points_total"] = len(yolo)
        results.to_csv(output / f"correlation_{point}.csv", index=False)
        np.save(output / f"yolo_heatmap_{point}.npy", yolo_map)
        maps[point] = yolo_map
        tables.append(results)

    background = background_image()
    if background is not None:
        background_warp = warp_image(background, homography, floor_size)
        coverage = true_in / len(truth)
        smooth = tables[0].iloc[0]
        plot_comparison(
            true_map, maps["head"], background_warp,
            f"Top-down floor view, frames {frames[0]}-{frames[-1]} ({coverage:.0%} of annotated heads inside "
            f"the rectangle)  ·  Pearson {smooth['pearson']:.3f}, Spearman {smooth['spearman']:.3f}",
            POINT_LABEL["head"], output / "heatmaps_floor_head.png",
            figsize=(13, 10), ends=("far end of the walkway", "camera side"), wrap=28,
            marks={name: warp_points(ellipse_points(e), homography) for name, e in LANDMARKS.items()})
        plot_warp_explained(background, background_warp, image_points, floor_size, homography,
                            true_map, maps["head"], coverage, frames, output / "warp_explained.png")
        plot_head_vs_foot(example_frame or frames[len(frames) // 2], split, homography, floor_size,
                          image_points, output / "head_vs_foot.png")
        save_floor_points(background, image_points, background_warp, output)

    camera = run_camera(split, frames, truth_img, output, background, cell=cell)

    print(pd.concat(tables, ignore_index=True).to_string(index=False))
    print(camera.to_string(index=False))
    print(f"Wrote results to {output}")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pick", action="store_true", help="Click the four floor points, then exit.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--floor-points", default=None,
                        help="Floor points JSON (default outputs/p4_outputs/heatmap/floor_points.json; "
                             "floor_points_wide.json is the wider option with corners outside the frame).")
    parser.add_argument("--sigma", type=float, default=8.0, help="Gaussian smoothing in floor pixels.")
    parser.add_argument("--cell", type=int, default=20, help="Coarse cell size for the cell correlation.")
    parser.add_argument("--example-frame", type=int, default=None,
                        help="Frame shown in head_vs_foot.png (default: middle of the split).")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.pick:
        background = background_image()
        if background is None:
            raise FileNotFoundError("Frames not found. Run download_dataset.py.")
        pick_floor_points(background)
        return
    run(args.split, args.unlock_test, args.sigma, args.cell, args.output, args.floor_points, args.example_frame)


if __name__ == "__main__":
    main()
