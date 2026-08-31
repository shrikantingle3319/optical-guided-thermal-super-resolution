from pathlib import Path

import numpy as np


# ============================================================
# DATASET PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMO_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "demo"
    / "sample_data"
)


# ============================================================
# AVAILABLE SAMPLE IDS
# ============================================================

def get_sample_ids():

    if not DEMO_DATA_DIR.exists():

        raise FileNotFoundError(
            f"Demo sample directory not found:\n"
            f"{DEMO_DATA_DIR}"
        )


    # Find all sample subdirectories (e.g. sample_001, sample_002, etc.)
    sample_dirs = sorted([
        p.name
        for p in DEMO_DATA_DIR.iterdir()
        if p.is_dir() and p.name.startswith("sample_")
    ])

    return sample_dirs


# ============================================================
# LOAD SAMPLE
# ============================================================

def load_sample(sample_number):

    sample_ids = get_sample_ids()


    if len(sample_ids) == 0:

        raise RuntimeError(
            "No demo samples were found."
        )


    # --------------------------------------------------------
    # sample_number is 1-based
    # --------------------------------------------------------

    index = sample_number - 1


    if index < 0 or index >= len(sample_ids):

        raise IndexError(
            f"Sample {sample_number} does not exist."
        )


    sample_id = sample_ids[index]
    sample_dir = DEMO_DATA_DIR / sample_id


    # --------------------------------------------------------
    # LOAD ARRAYS
    # --------------------------------------------------------

    optical_path = sample_dir / "optical.npy"
    thermal_lr_path = sample_dir / "thermal_lr.npy"
    thermal_hr_path = sample_dir / "thermal_hr.npy"

    if not optical_path.exists():
        raise FileNotFoundError(f"Optical file not found: {optical_path}")
    if not thermal_lr_path.exists():
        raise FileNotFoundError(f"Thermal LR file not found: {thermal_lr_path}")
    if not thermal_hr_path.exists():
        raise FileNotFoundError(f"Thermal HR file not found: {thermal_hr_path}")


    optical = np.load(optical_path).astype(np.float32)
    thermal_lr = np.load(thermal_lr_path).astype(np.float32)
    thermal_hr = np.load(thermal_hr_path).astype(np.float32)


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if optical.shape != (7, 264, 264):

        raise ValueError(
            "Unexpected optical shape: "
            f"{optical.shape}. "
            "Expected (7, 264, 264)."
        )


    if thermal_lr.shape != (2, 132, 132):

        raise ValueError(
            "Unexpected thermal LR shape: "
            f"{thermal_lr.shape}. "
            "Expected (2, 132, 132)."
        )


    if thermal_hr.shape != (2, 264, 264):

        raise ValueError(
            "Unexpected thermal HR shape: "
            f"{thermal_hr.shape}. "
            "Expected (2, 264, 264)."
        )


    return (
        optical,
        thermal_lr,
        thermal_hr
    )