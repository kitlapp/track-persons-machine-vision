"""
canny_trackbar.py - P3: live tuning of Canny edge detection with trackbars (as in the course's trackbarCanny.py, L12).

Run from the source-experiment (or source) folder, with the CV environment active:
    python canny_trackbar.py

Sliders:
    frame (401+)        : development frame 401-800 (frame = 401 + slider; test frames stay locked)
    T1 (low)            : Canny low hysteresis threshold (used as it is, on the |Gx| + |Gy| edge-strength scale)
    T2 (high)           : Canny high hysteresis threshold (used as it is)
    vertical only       : 0 = all edges, 1 = keep only vertical edges (Sobel |Gx| > |Gy|), as in the P3 edge cut
    ROI + equalization  : 0 = P1's preprocessing (gray -> Gaussian 3x3), as in P3_Edges_P1-pipeline
                          1 = final pipeline's preprocessing (gray -> ROI -> equalization -> Gaussian 3x3),
                              as in P3_Edges_New-pipeline section 7
Keys:
    S   : save a screenshot (outputs/p3_outputs/canny_trackbar_frame<N>_T1_T2[_vertical][_roi_eq].png)
    Esc : quit
"""
from pathlib import Path
import numpy as np
import cv2
from scipy.io import loadmat

project = Path(__file__).resolve().parent.parent
folder = project / "mall_dataset"
output = project / "outputs" / "p3_outputs"
output.mkdir(parents=True, exist_ok=True)

GAUSSIAN = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16
roi = loadmat(folder / "perspective_roi.mat", simplify_cells=True)["roi"]["mask"] > 0   # True = walkway
roi_edge, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)


def equalize_roi(gray):
    """Course recipe (histogram -> CDF -> masking -> formula -> lookup table), ROI pixels only."""
    pixels = gray[roi]
    hist, _ = np.histogram(pixels, bins=256, range=(0, 256))
    cdf = np.ma.masked_equal(hist.cumsum(), 0)
    cdf = (cdf - cdf.min()) * 255 / (pixels.size - cdf.min())
    lookup = np.ma.filled(np.round(cdf), 0).astype(np.uint8)
    return lookup[gray]


def read_smooth(n, roi_eq):
    """Development frame -> preprocessing -> Gaussian 3x3.
    roi_eq False: gray -> Gaussian (P1).  roi_eq True: gray -> ROI -> equalization -> Gaussian (final pipeline)."""
    assert 401 <= n <= 800, "Only development frames 401-800."
    image = cv2.imread(str(folder / "frames" / f"seq_{n:06d}.jpg"))
    assert image is not None, f"Missing frame {n}"
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if roi_eq:
        gray = np.where(roi, gray, 0).astype(np.uint8)
        gray = equalize_roi(gray)
        gray[~roi] = 0
    return cv2.filter2D(gray, -1, GAUSSIAN, borderType=cv2.BORDER_REFLECT_101)


win = "Canny trackbar (S = save, Esc = quit)"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
nothing = lambda v: None
cv2.createTrackbar("frame (401+)", win, 100, 399, nothing)   # 401 + 100 = frame 501
cv2.createTrackbar("T1 (low)", win, 100, 500, nothing)
cv2.createTrackbar("T2 (high)", win, 200, 500, nothing)
cv2.createTrackbar("vertical only", win, 0, 1, nothing)
cv2.createTrackbar("ROI + equalization", win, 0, 1, nothing)

cache = {}
while True:
    n = 401 + cv2.getTrackbarPos("frame (401+)", win)
    t1 = cv2.getTrackbarPos("T1 (low)", win)
    t2 = cv2.getTrackbarPos("T2 (high)", win)
    vertical = cv2.getTrackbarPos("vertical only", win) == 1
    roi_eq = cv2.getTrackbarPos("ROI + equalization", win) == 1

    if (n, roi_eq) not in cache:
        smooth = read_smooth(n, roi_eq)
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
        cache[(n, roi_eq)] = (smooth, np.abs(gx) > np.abs(gy))
    smooth, is_vertical = cache[(n, roi_eq)]

    edges = cv2.Canny(smooth, t1, t2)
    if vertical:
        edges[~is_vertical] = 0
    if roi_eq:
        edges[~roi] = 0                            # no edges outside the walkway (e.g. along the ROI border)

    left = cv2.cvtColor(smooth, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    if roi_eq:
        cv2.drawContours(right, roi_edge, -1, (128, 128, 128), 1)   # ROI border in grey
    area = roi.sum() if roi_eq else edges.size
    share = (edges > 0).sum() / area * 100
    prep = "ROI + equalization" if roi_eq else "P1 (gray + Gaussian)"
    label = (f"Frame {n}  T1={t1}  T2={t2}  {'vertical only' if vertical else 'all edges'}  "
             f"{prep}  ({share:.1f}% edge pixels{' in ROI' if roi_eq else ''})")
    cv2.rectangle(left, (0, 0), (left.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(left, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    cv2.putText(right, "Canny edges", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    panel = np.hstack((left, right))
    cv2.imshow(win, panel)

    key = cv2.waitKey(50) & 0xFF
    if key == 27:                                  # Esc
        break
    if key in (ord("s"), ord("S")):                # save a screenshot
        name = (f"canny_trackbar_frame{n}_{t1}_{t2}{'_vertical' if vertical else ''}"
                f"{'_roi_eq' if roi_eq else ''}.png")
        cv2.imwrite(str(output / name), panel)
        print("Saved:", output / name)

cv2.destroyAllWindows()
