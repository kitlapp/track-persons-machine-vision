# tune_pipeline.py  -  P3: see live how P1's settings change the blobs.
# Run from the source-experiment folder, with the CV environment active:
#     python tune_pipeline.py
# Esc closes the window; S saves a screenshot to outputs/p3_outputs.
# Only development frames 401-800 can be shown.
#
# Simplified version of P1's pipeline for exploring the settings live:
# it uses ONE pooled background (not P1's dual A/B) and no equalization.
#
# Sliders (change live): frame, threshold, min area, opening iterations,
#                        kernel shape, ROI on/off, min width, min height.
# Fixed (need a new background to change): grayscale, Gaussian 3x3 blur,
#                        pooled median background of frames 1, 5, ..., 397.

from pathlib import Path
import numpy as np
import cv2
from scipy.io import loadmat

project = Path(__file__).resolve().parent.parent
folder = project / "mall_dataset"
output = project / "outputs" / "p3_outputs"        # P3's own folder (not P1's)
output.mkdir(parents=True, exist_ok=True)

# ---------- fixed settings (same as P1's Parameters cell) ----------
gaussian = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16
BLUR_BORDER = cv2.BORDER_REFLECT_101
background_ids = list(range(1, 401, 4))
KERNELS = {0: ("vertical 3x1", (3, 1)), 1: ("square 3x3", (3, 3))}
CC_CONNECTIVITY = 8
MAX_AREA_SHARE = 0.25

# ---------- data ----------
heads = loadmat(folder / "mall_gt.mat", simplify_cells=True)["frame"]
roi_mask = loadmat(folder / "perspective_roi.mat", simplify_cells=True)["roi"]["mask"] > 0
roi_edges, _ = cv2.findContours(roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)


def read_frame(n):
    assert 1 <= n <= 800, "Test frames (801-2000) are locked until the final run."
    image = cv2.imread(str(folder / "frames" / f"seq_{n:06d}.jpg"))
    assert image is not None, f"Missing frame {n}"
    return image


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.filter2D(gray, -1, gaussian, borderType=BLUR_BORDER)


def true_heads(n):
    return np.asarray(heads[n - 1]["loc"]).reshape(-1, 2) - 1   # MATLAB starts at 1


# ---------- background: load the saved picture, or build it once and save it ----------
bg_path = output / "background_pooled.png"
if bg_path.is_file():
    background = cv2.imread(str(bg_path), cv2.IMREAD_GRAYSCALE)
    print("Background loaded:", bg_path)
else:
    print("Building the background from 100 frames (once)...")
    samples = np.stack([preprocess(read_frame(n)) for n in background_ids])
    background = np.median(samples, axis=0).round().astype(np.uint8)
    cv2.imwrite(str(bg_path), background)
    print("Background saved:", bg_path)

# ---------- window and sliders (start values = P1's settings) ----------
win = "P3 tuning  (Esc to quit)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
nothing = lambda v: None
cv2.createTrackbar("frame 401+", win, 100, 399, nothing)    # 401 + 100 = frame 501
cv2.createTrackbar("threshold", win, 20, 80, nothing)
cv2.createTrackbar("min area", win, 120, 500, nothing)
cv2.createTrackbar("open iters", win, 1, 5, nothing)
cv2.createTrackbar("kernel 0=vert 1=sq", win, 0, 1, nothing)
cv2.createTrackbar("ROI 0=off 1=on", win, 0, 1, nothing)
cv2.createTrackbar("min width", win, 3, 30, nothing)
cv2.createTrackbar("min height", win, 6, 60, nothing)

cache = {}
while True:
    n = 401 + cv2.getTrackbarPos("frame 401+", win)
    threshold = cv2.getTrackbarPos("threshold", win)
    min_area = cv2.getTrackbarPos("min area", win)
    iters = cv2.getTrackbarPos("open iters", win)
    shape_name, shape = KERNELS[cv2.getTrackbarPos("kernel 0=vert 1=sq", win)]
    use_roi = cv2.getTrackbarPos("ROI 0=off 1=on", win) == 1
    min_w = cv2.getTrackbarPos("min width", win)
    min_h = cv2.getTrackbarPos("min height", win)

    if n not in cache:                       # read each frame only once
        frame = read_frame(n)
        cache[n] = (frame, preprocess(frame))
    frame, smooth = cache[n]

    # background subtraction + threshold
    diff = cv2.absdiff(smooth, background)
    if use_roi:
        diff[~roi_mask] = 0                  # ignore everything outside the walkway
    mask = np.where(diff > threshold, 255, 0).astype(np.uint8)

    # opening = erosion, then dilation
    if iters > 0:
        kernel = np.ones(shape, np.uint8)
        mask = cv2.dilate(cv2.erode(mask, kernel, iterations=iters), kernel, iterations=iters)

    # connected components + blob filter
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=CC_CONNECTIVITY)
    shown = frame.copy()
    blobs = 0
    for x, y, w, h, area in stats[1:]:
        if area >= min_area and w >= min_w and h >= min_h and area <= MAX_AREA_SHARE * mask.size:
            cv2.rectangle(shown, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            blobs += 1

    # true people (only those inside the ROI when the ROI is on)
    points = true_heads(n)
    if use_roi:
        xs = np.clip(np.rint(points[:, 0]).astype(int), 0, 639)
        ys = np.clip(np.rint(points[:, 1]).astype(int), 0, 479)
        points = points[roi_mask[ys, xs]]
        cv2.drawContours(shown, roi_edges, -1, (0, 0, 255), 1)
    for px, py in points:
        cv2.circle(shown, (int(round(px)), int(round(py))), 3, (0, 0, 255), -1)

    text = f"Frame {n}: {blobs} blobs vs {len(points)} people (error {blobs - len(points):+d})"
    cv2.putText(shown, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    settings = f"thr {threshold} | area {min_area} | open {iters}x {shape_name} | w>={min_w} h>={min_h} | ROI {'on' if use_roi else 'off'}"
    mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.putText(mask_view, settings, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    cv2.imshow(win, np.hstack([shown, mask_view]))
    key = cv2.waitKey(50)
    if key == 27:                            # Esc
        break
    if key in (ord("s"), ord("S")):          # S = save a screenshot for the report
        out = output / f"tune_frame{n}_thr{threshold}_area{min_area}.png"
        cv2.imwrite(str(out), np.hstack([shown, mask_view]))
        print("Saved:", out)

cv2.destroyAllWindows()
