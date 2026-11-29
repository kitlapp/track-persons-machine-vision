from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile
from shutil import copyfileobj

# Official dataset source and local destination.
URL = "https://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip"
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "mall_dataset"

# Expected dataset contents.
FILES = [
    "demo.m",
    "mall_feat.mat",
    "mall_gt.mat",
    "perspective_roi.mat",
    "readme.txt",
]

FRAMES = [
    f"frames/seq_{i:06d}.jpg"
    for i in range(1, 2001)
]

EXPECTED_FILES = FILES + FRAMES


def validate_dataset(folder: Path) -> bool:
    """Check that all expected dataset files exist and are non-empty."""
    return all(
        (folder / name).is_file()
        and (folder / name).stat().st_size > 0
        for name in EXPECTED_FILES
    )


def main():
    # Avoid downloading an already installed dataset.
    if validate_dataset(DATASET_DIR):
        print("Dataset is already available.")
        return

    # Do not overwrite an existing incomplete dataset.
    if DATASET_DIR.exists():
        raise RuntimeError("An incomplete dataset directory already exists.")

    # Use temporary storage to avoid incomplete installations.
    with TemporaryDirectory(
        dir=PROJECT_ROOT, prefix=".mall_download-"
    ) as temp:

        temp_dir = Path(temp)
        archive = temp_dir / "mall_dataset.zip"
        extracted = temp_dir / "mall_dataset"

        print("Downloading Mall dataset...")
        urlretrieve(URL, archive)

        print("Extracting dataset...")

        with ZipFile(archive) as zip_file:
            # Identify the archive's internal root directory.
            names = zip_file.namelist()
            gt_files = [
                name for name in names
                if name.split("/")[-1] == "mall_gt.mat"
            ]

            if len(gt_files) != 1:
                raise RuntimeError("Unexpected archive structure.")

            prefix = gt_files[0].removesuffix("mall_gt.mat")

            # Extract only expected files using controlled destination paths.
            for name in EXPECTED_FILES:
                target = extracted / name
                target.parent.mkdir(parents=True, exist_ok=True)

                with zip_file.open(prefix + name) as src:
                    with target.open("wb") as dst:
                        copyfileobj(src, dst)

        # Validate before moving the dataset into its final location.
        if not validate_dataset(extracted):
            raise RuntimeError("Dataset validation failed.")

        extracted.rename(DATASET_DIR)

    print("Dataset successfully installed.")
    print("Location:", DATASET_DIR)


if __name__ == "__main__":
    main()