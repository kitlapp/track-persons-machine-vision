"""Shared paths, frame ranges and ground-truth loading."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT / "mall_dataset"
OUTPUTS = PROJECT / "outputs"

DEVELOPMENT = (401, 800)
FINAL_TEST = (801, 2000)

# crowd levels: quiet < 25, crowded > 35
QUIET_BELOW = 25
CROWDED_ABOVE = 35


def frame_range(split, unlock_test=False):
    """Return the list of frame numbers for 'dev' or 'test'."""
    if split == "dev":
        first, last = DEVELOPMENT
    elif split == "test":
        if not unlock_test:
            raise PermissionError(
                "Final-test frames 801-2000 are locked. Pass unlock_test=True "
                "(--unlock-test) only for the agreed final run."
            )
        first, last = FINAL_TEST
    else:
        raise ValueError(f"Unknown split: {split!r}")
    return list(range(first, last + 1))


def crowd_level(true_count):
    if true_count < QUIET_BELOW:
        return "quiet"
    if true_count > CROWDED_ABOVE:
        return "crowded"
    return "medium"


_head_records = None


def load_heads(frame, allowed=None):
    """Return the ground-truth head dots of one frame as an (N, 2) array of (x, y)."""
    global _head_records
    if allowed is not None:
        assert allowed[0] <= frame <= allowed[1], f"Frame {frame} outside {allowed}"
    if _head_records is None:
        gt_file = DATASET / "mall_gt.mat"
        if not gt_file.is_file():
            raise FileNotFoundError(
                f"{gt_file} not found. Run download_dataset.py from the project root."
            )
        truth = loadmat(gt_file, simplify_cells=True)
        _head_records = np.asarray(truth["frame"], dtype=object).reshape(-1)
    return np.asarray(_head_records[frame - 1]["loc"], dtype=float).reshape(-1, 2) - 1


_roi_mask = None


def load_roi_mask():
    """The dataset's region of interest (480 x 640, 1 = inside) from perspective_roi.mat."""
    global _roi_mask
    if _roi_mask is None:
        roi_file = DATASET / "perspective_roi.mat"
        if not roi_file.is_file():
            raise FileNotFoundError(f"{roi_file} not found. Run download_dataset.py from the project root.")
        _roi_mask = np.asarray(loadmat(roi_file, simplify_cells=True)["roi"]["mask"]).astype(bool)
    return _roi_mask


def inside_roi(points):
    mask = load_roi_mask()
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x = np.clip(np.round(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    y = np.clip(np.round(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[y, x]


def ground_truth_available():
    return (DATASET / "mall_gt.mat").is_file()
