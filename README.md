# Track persons — Machine Vision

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

### 2.2 Dataset structure

```text
mall_dataset/
├── frames/
├── demo.m
├── mall_feat.mat
├── mall_gt.mat
├── perspective_roi.mat
└── readme.txt
```

The `mall_dataset/` directory is excluded from Git using `.gitignore`.

**IMPORTANT: The same directory structure must be maintained to ensure consistent dataset access across all project 
components. There is no need to manually download or extract the dataset.**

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

### 3.2. Traditional machine Vision Approach 2

### 3.3. YOLO

- `yolo_implementation.ipynb`: Implements and evaluates people detection and counting using YOLO on the Mall Dataset,
  including model and parameter optimisation, final testing and result export.

  The main outputs are stored in `outputs/yolo_outputs/`:

  - `development_boxes.csv`: Bounding boxes and estimated head coordinates for the development frames.
  - `development_counts.csv`: Actual and predicted people counts per development frame.
  - `test_boxes.csv`: Bounding boxes and estimated head coordinates for the testing frames.
  - `test_counts.csv`: Actual and predicted people counts per testing frame.
  - `test_summary.csv`: Final model configuration, evaluation metrics and execution time.

### 3.4. P4