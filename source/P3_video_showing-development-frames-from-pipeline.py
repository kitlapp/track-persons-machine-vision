"""
P3_video_showing-development-frames-from-pipeline.py - P3: run the final people-counting pipeline on a sequence of Mall frames
and save a demo video with green boxes, a live count and the processing speed (FPS).

Final pipeline (frozen 13 Dec 2026, chosen on development frames 401-800):
  gray -> ROI -> equalization (ROI pixels) -> Gaussian 3x3
  -> dual median background (A, B) -> threshold 20 -> opening 3x1
  -> connected components (8) -> size filter (area >= 120, w >= 3, h >= 6, <= 25% of image)
  -> count = number of boxes

Run from the source folder, with the CV environment active:
    python P3_video_showing-development-frames-from-pipeline.py
In the preview window: Space = pause / continue; while paused, Left/Right arrow (or A/D)
= previous / next frame; Esc = stop early.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import cv2
from scipy.io import loadmat

# =============================== SETTINGS ===============================
FIRST_FRAME, LAST_FRAME = 401, 800       # frames to process (demo)
ALLOW_TEST     = False                   # set True ONLY for the agreed final run on 801-2000
SHOW_PREVIEW   = True                    # show the live window while processing
VIDEO_FPS      = 5                       # playback speed of the saved video (frames per second)
PREVIEW_DELAY_MS = 200                   # pause per frame in the live window (200 ms = about 5 frames per second)
SHOW_TRUTH     = True                    # also print the true count on the frame

# Final pipeline settings
BACKGROUND_IDS = list(range(1, 401, 4))  # 1, 5, ..., 397
GAUSSIAN       = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16
THRESHOLD      = 20
OPEN_KERNEL    = np.ones((3, 1), np.uint8)   # vertical 3x1
OPEN_ITERATIONS = 1
MIN_AREA, MIN_WIDTH, MIN_HEIGHT, MAX_AREA_SHARE = 120, 3, 6, 0.25

# =============================== PATHS ===============================
project = Path(__file__).resolve().parent.parent
folder  = project / "mall_dataset"
output  = project / "outputs" / "p3_final_pipeline"
output.mkdir(parents=True, exist_ok=True)

roi = loadmat(folder / "perspective_roi.mat", simplify_cells=True)["roi"]["mask"] > 0
truth = loadmat(folder / "mall_gt.mat", simplify_cells=True)["frame"]


# =============================== STEPS ===============================
def read_frame(n):
    """Frames 801-2000 are locked unless ALLOW_TEST is True."""
    limit = 2000 if ALLOW_TEST else 800
    assert 1 <= n <= limit, f"Frame {n} is locked (set ALLOW_TEST=True only for the final run)."
    image = cv2.imread(str(folder / "frames" / f"seq_{n:06d}.jpg"))
    assert image is not None, f"Missing frame {n}"
    return image


def equalize_roi(gray):
    """Course recipe: histogram -> CDF -> masking -> formula -> lookup table, ROI pixels only."""
    pixels = gray[roi]
    hist, _ = np.histogram(pixels, bins=256, range=(0, 256))
    cdf = np.ma.masked_equal(hist.cumsum(), 0)
    cdf = (cdf - cdf.min()) * 255 / (pixels.size - cdf.min())
    lookup = np.ma.filled(np.round(cdf), 0).astype(np.uint8)
    return lookup[gray]


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                         # 1. gray
    gray = np.where(roi, gray, 0).astype(np.uint8)                         # 2. ROI
    gray = equalize_roi(gray)                                              # 3. equalization
    gray[~roi] = 0
    return cv2.filter2D(gray, -1, GAUSSIAN, borderType=cv2.BORDER_REFLECT_101)   # 4. Gaussian


def build_backgrounds():
    """Dual median background, saved once and reused."""
    a_path, b_path = output / "background_A.png", output / "background_B.png"
    if a_path.is_file() and b_path.is_file():
        return cv2.imread(str(a_path), 0), cv2.imread(str(b_path), 0)
    print("Building backgrounds from 100 frames (once)...")
    samples = np.stack([preprocess(read_frame(n)) for n in BACKGROUND_IDS])
    a = np.median(samples[:50], axis=0).round().astype(np.uint8)
    b = np.median(samples[50:], axis=0).round().astype(np.uint8)
    cv2.imwrite(str(a_path), a)
    cv2.imwrite(str(b_path), b)
    return a, b


def count_people(image, background_a, background_b):
    """Returns the boxes and the cleaned mask for one frame."""
    smooth = preprocess(image)
    difference = np.minimum(cv2.absdiff(smooth, background_a), cv2.absdiff(smooth, background_b))
    difference[~roi] = 0
    mask = np.where(difference > THRESHOLD, 255, 0).astype(np.uint8)       # threshold
    mask = cv2.erode(mask, OPEN_KERNEL, iterations=OPEN_ITERATIONS)        # opening:
    mask = cv2.dilate(mask, OPEN_KERNEL, iterations=OPEN_ITERATIONS)       #   erode, then dilate
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for region in range(1, n):
        x, y, w, h, area = map(int, stats[region])
        if area >= MIN_AREA and w >= MIN_WIDTH and h >= MIN_HEIGHT and area <= MAX_AREA_SHARE * mask.size:
            boxes.append((x, y, w, h))
    return boxes, mask


def true_count(n):
    heads = np.asarray(truth[n - 1]["loc"]).reshape(-1, 2) - 1
    xs = np.clip(np.rint(heads[:, 0]).astype(int), 0, roi.shape[1] - 1)
    ys = np.clip(np.rint(heads[:, 1]).astype(int), 0, roi.shape[0] - 1)
    return int(roi[ys, xs].sum())


# =============================== MAIN LOOP ===============================
LEFT_KEYS  = {2424832, 65361, ord("a"), ord("A")}    # Left arrow (Windows / Linux) or A = previous frame
RIGHT_KEYS = {2555904, 65363, ord("d"), ord("D")}    # Right arrow (Windows / Linux) or D = next frame


def make_panel(n, background_a, background_b, roi_edge):
    """Process one frame and draw boxes, ROI, count and FPS. Returns the picture and one result row."""
    t0 = time.time()
    image = read_frame(n)
    boxes, mask = count_people(image, background_a, background_b)
    seconds = time.time() - t0
    fps = 1 / seconds if seconds > 0 else 0.0
    true = true_count(n)

    shown = image.copy()
    cv2.drawContours(shown, roi_edge, -1, (255, 255, 255), 1)                       # ROI border
    for x, y, w, h in boxes:
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 0), 2)                  # green boxes
    text = f"Frame {n}  Count: {len(boxes)}"
    if SHOW_TRUTH:
        text += f"  True: {true}"
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(shown, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(shown, f"{fps:.1f} FPS", (shown.shape[1] - 110, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)                                # foreground mask
    cv2.putText(mask_view, "Foreground mask", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    panel = np.hstack((shown, mask_view))                                             # side by side
    row = {"frame": n, "count": len(boxes), "true": true, "seconds": round(seconds, 4)}
    return panel, row


def main():
    background_a, background_b = build_backgrounds()
    roi_edge, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    video_path = output / f"demo_frames_{FIRST_FRAME}_{LAST_FRAME}.mp4"
    frames = list(range(FIRST_FRAME, LAST_FRAME + 1))
    writer = None
    rows, written = [], set()
    paused = False
    i = 0
    start = time.time()

    while i < len(frames):
        n = frames[i]
        panel, row = make_panel(n, background_a, background_b, roi_edge)

        # Each frame goes into the video and the table only once, in order
        if n not in written:
            if writer is None:
                h, w = panel.shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
            writer.write(panel)
            rows.append(row)
            written.add(n)
            if len(written) % 100 == 0:
                print(f"processed {len(written)} frames")

        if not SHOW_PREVIEW:
            i += 1
            continue

        title = "P3 demo: Space = pause/continue, Left/Right (or A/D) = step when paused, Esc = stop"
        cv2.imshow(title, panel)
        key = cv2.waitKeyEx(0 if paused else PREVIEW_DELAY_MS)

        if key == 27:                                   # Esc: stop
            break
        if key == 32:                                   # Space: pause / continue
            paused = not paused
            if paused:
                continue                                # stay on this frame
            i += 1
            continue
        if paused:
            if key in LEFT_KEYS:
                i = max(0, i - 1)                       # previous frame
            elif key in RIGHT_KEYS:
                i = min(len(frames) - 1, i + 1)          # next frame
            continue                                    # any other key: stay
        i += 1                                          # playing: next frame

    total = time.time() - start
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    table = pd.DataFrame(rows)
    table["error"] = table["count"] - table["true"]
    table.to_csv(output / f"counts_frames_{FIRST_FRAME}_{LAST_FRAME}.csv", index=False)
    print(f"Saved video: {video_path}")
    print(f"Frames: {len(table)} | pipeline speed: {1 / table['seconds'].mean():.1f} FPS "
          f"(wall clock incl. preview pause: {len(table) / total:.1f} FPS)")
    print(f"MAE on these frames: {table['error'].abs().mean():.3f} | bias: {table['error'].mean():+.3f}")


if __name__ == "__main__":
    main()
