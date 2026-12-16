# Detect and Count Persons

## 1. Environment setup

The project uses Python 3.12 and uv for dependency and virtual environment management.

The project can be downloaded from GitHub as a ZIP file or cloned using Git. Git is not required for local execution.

### 1.1 Install uv on Windows

If uv is not installed, open PowerShell or Command Prompt on Windows and execute:

```powershell
winget install --id=astral-sh.uv -e --source winget
```

The command applies the following security measures:

- `--id=astral-sh.uv`: Specifies the package identifier.
- `-e`: Requires an exact package match.
- `--source winget`: Restricts the package source to the WinGet repository.
- SHA-256 verification: WinGet verifies the integrity of the downloaded installer before installation.

Restart the terminal and verify the installation:

```powershell
uv --version
```

### 1.2 Configure the environment

Open a terminal in the project root (the directory containing `pyproject.toml`) and execute:

```powershell
uv sync --locked
```

The command performs the following operations:

- Creates the virtual environment (`.venv`).
- Downloads a compatible Python version if Python 3.12 is not available locally.
- Installs the required Python packages based on `uv.lock`.
- Preserves the existing `uv.lock` file.

There is no need to manually create a virtual environment or install individual packages.

### 1.3 Dependency management and security

The project uses `pyproject.toml` to define its dependencies and security configuration, and `uv.lock` to store the 
resolved package versions and hashes.

The following security measures are applied:

| Security measure | Description |
|---|---|
| `exclude-newer = "7 days"` | Excludes package artifacts published within the last seven days during dependency resolution. |
| `no-build = true` | Prevents new builds of third-party packages from source. |
| `index-strategy = "first-index"` | Reduces the risk of dependency confusion attacks. |
| Official PyPI index | Defines the official Python Package Index as the default package source. |
| SHA-256 hashes | Verifies the integrity of downloaded package artifacts. |
| `--locked` | Prevents changes to the existing lockfile during environment setup. |

These measures reduce security risks and ensure consistent dependency versions across the team. However, they do not 
guarantee that all packages are free from vulnerabilities.

## 2. Dataset setup

The project uses the [Mall Dataset](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html), which contains 
2,000 image frames, ground-truth annotations and additional files for crowd analysis.

The ground-truth annotations contain the coordinates of each person's head in each frame and are used to evaluate the 
performance of the detection algorithms.

Due to its size (approximately 90 MB), the dataset is not included in the GitHub repository. Instead, the 
`download_dataset.py` script automates its download and extraction.

### 2.1 Download the dataset

After setting up the Python environment, execute the following command from the project root:

```powershell
uv run --locked python download_dataset.py
```

The script performs the following operations:

- Downloads the dataset from its official source using HTTPS.
- Extracts the required files into the `mall_dataset/` directory.
- Verifies that all 2,000 frames and the required files exist and are not empty.
- Removes temporary download files.
- Skips the download if the dataset is already available locally.

For security reasons, the script extracts only the expected files and does not execute any downloaded code or 
overwrite an existing dataset directory.

### 2.2 Manual dataset setup and directory structure

If the Mall Dataset is already available locally or is downloaded manually from its official source,
the `download_dataset.py` script does not need to be executed.

Place the dataset in the local project root and maintain the following directory structure:

```text
mall_dataset/
├── frames/
├── demo.m
├── mall_feat.mat
├── mall_gt.mat
├── perspective_roi.mat
└── readme.txt
```

The `frames/` directory must contain all 2,000 image frames with their original filenames.

The `mall_dataset/` directory is excluded from Git using `.gitignore` and is not included in the
GitHub repository.

**IMPORTANT: The same directory structure and original filenames must be maintained to ensure
consistent dataset access across all project components.**

### 2.3 Dataset Reference and Acknowledgements

The Mall Dataset was developed by Ke Chen, Chen Change Loy, Shaogang Gong and Tao Xiang for crowd counting and
profiling research.

The project team acknowledges and thanks the authors for making the dataset publicly available and supporting
academic research in computer vision.

The dataset is used for academic purposes only, following the usage restrictions defined by its creators.

**Reference:**

Chen, K., Loy, C. C., Gong, S., & Xiang, T. (2012). *Feature Mining for Localised Crowd Counting*. British Machine
Vision Conference (BMVC).

**Official dataset source:** [Mall Dataset](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html)

## 3. Files

### 3.1. Traditional Machine Vision Approach 1

- `traditional_mv_methods_approach_1.ipynb`: Implements and evaluates people detection and counting using traditional
  machine vision techniques, including median background estimation, background subtraction, binary thresholding,
  morphological opening and connected component filtering.

  The main outputs are stored in `outputs/traditional_people_count/`:

  - `development_boxes.csv`: Bounding boxes and estimated head coordinates for the development frames.
  - `development_counts.csv`: Actual and predicted people counts per development frame.
  - `test_boxes.csv`: Bounding boxes and estimated head coordinates for the testing frames.
  - `test_counts.csv`: Actual and predicted people counts per testing frame.
  - `metrics.csv`: Evaluation metrics for the development and testing frames.

### 3.2. Traditional Machine Vision Approach 2

Final Pipeline decided: gray → ROI → histogram equalization (ROI pixels) → Gaussian 3×3 → Approach 1 dual median
background (`dual_vertical`) → threshold 20 → opening 3×1 → connected components → size filter → count.
Development MAE 4.75 (frames 401–800); test MAE 5.60 (frames 801–2000).

- `P3_Final_Pipeline.ipynb`: The final pipeline with frozen parameters, run once on development and test frames;
  saves the box, count and summary CSVs to `outputs/p3_final_pipeline/` and shows the error by crowd level.
- `P3_video_showing-development-frames-from-pipeline.py`: Runs the final pipeline frame by frame and makes a demo
  video: the frame with ROI, boxes, count and FPS on the left, the foreground mask on the right.

  Experimental files are stored in `source-experiment/`:

  - `P3_Edges_P1-pipeline.ipynb`: Experiments on Approach 1 original pipeline (no ROI, no equalization):
    Sobel/Canny, cutting the mask along vertical Canny edges, and perspective-weighted blob sizes.
  - `P3_Edges_New-pipeline.ipynb`: The road to the final pipeline: ROI + equalization (with histograms),
    threshold choice, Approach 1 split and the edge cut on top, four versions side by side, and erosion/dilation.
  - `P3_MOG2_FrameDifferencing.ipynb`: Other ways to make the foreground mask, counted the same way: MOG2
    (with a grid search) and two-/three-frame differencing, compared with the final pipeline.
  - `canny_trackbar.py`: Interactive window with sliders (frame, Canny T1/T2, vertical edges only,
    ROI + equalization) to see how the Canny thresholds change the edges.
  - `tune_pipeline.py`: Interactive window with sliders to try threshold and size-filter values of the
    simplified pipeline on development frames.

  The main outputs are stored in `outputs/p3_final_pipeline/`:

  - `development_boxes.csv`, `test_boxes.csv`: One row per detected box (frame, x, y, width, height)
    for frames 401–800 and 801–2000.
  - `development_counts.csv`, `test_counts.csv`: One row per frame: predicted count, true count,
    error, TP/FP/FN and time.
  - `development_summary.csv`, `test_summary.csv`: MAE, RMSE, bias, precision, recall and F1 for the
    whole set and each half.
  - `background_A.png`, `background_B.png`: The two median backgrounds (frames 1–197 and 201–397),
    reused by the video script.

All parameters were chosen on development frames 401–800 only; test frames 801–2000 were used once, at the end.
Approach 1 `dual_vertical` method is the base of the final pipeline decided for Traditional Methods

### 3.3. YOLO

The pretrained YOLO26 model weights (`yolo26n.pt` and `yolo26s.pt`) are included in the `models/` directory.
No additional model download is required.

- `yolo_implementation.ipynb`: Implements and evaluates people detection and counting using YOLO on the Mall Dataset,
  including model and parameter optimisation, final testing and result export.

  The main outputs are stored in `outputs/yolo_outputs/`:

  - `development_boxes.csv`: Bounding boxes and estimated head coordinates for the development frames.
  - `development_counts.csv`: Actual and predicted people counts per development frame.
  - `test_boxes.csv`: Bounding boxes and estimated head coordinates for the testing frames.
  - `test_counts.csv`: Actual and predicted people counts per testing frame.
  - `test_summary.csv`: Final model configuration, evaluation metrics and execution time.

### 3.4. Evaluations

For every counting method the same code is used to run on the same ground truth (`mall_gt.mat`), and count error
is computed (MAE, RMSE, bias) along with detection performance (precision, recall, F1, using one common Hungarian
head-in-box matcher), breaking all this down by crowd level, distance from the camera and ROI.

In addition occupancy heatmaps were made describing where each method thinks people are, both in the camera image
and in a top-down floor view, obtained via a perspective warp, and compare these to the true heatmap.

Run `uv run --locked python -m source.evaluate_methods --split test --unlock-test` (and then
`source.evaluation_plots` and `source.occupancy_heatmaps` the same way).

The main outputs are stored in `outputs/evaluation_and_heatmaps/`.
