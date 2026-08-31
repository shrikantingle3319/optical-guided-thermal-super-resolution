# from pathlib import Path

# import torch
# import streamlit as st

# from src.models.model import (
#     ThermalCNN,
#     OpticalGuidedCNN
# )


# # ============================================================
# # PROJECT PATH
# # ============================================================

# PROJECT_ROOT = Path(__file__).resolve().parent.parent

# MODEL_DIR = PROJECT_ROOT / "models"

# OPTICAL_GUIDED_CHECKPOINT = (
#     MODEL_DIR / "optical_guided_cnn.pth"
# )

# THERMAL_CHECKPOINT = (
#     MODEL_DIR / "thermal_cnn.pth"
# )


# # ============================================================
# # DEVICE
# # ============================================================

# DEVICE = torch.device(
#     "cuda"
#     if torch.cuda.is_available()
#     else "cpu"
# )


# # ============================================================
# # LOAD OPTICAL-GUIDED MODEL
# # ============================================================

# @st.cache_resource
# def load_optical_guided_model(device_str):

#     device = torch.device(device_str)

#     if not OPTICAL_GUIDED_CHECKPOINT.exists():

#         raise FileNotFoundError(
#             "Optical-guided checkpoint not found:\n"
#             f"{OPTICAL_GUIDED_CHECKPOINT}"
#         )


#     model = OpticalGuidedCNN()


#     checkpoint = torch.load(
#         OPTICAL_GUIDED_CHECKPOINT,
#         map_location=device
#     )


#     model.load_state_dict(
#         checkpoint
#     )


#     model.to(device)

#     model.eval()


#     return model


# # ============================================================
# # LOAD THERMAL-ONLY MODEL
# # ============================================================

# @st.cache_resource
# def load_thermal_model(device_str):

#     device = torch.device(device_str)

#     if not THERMAL_CHECKPOINT.exists():

#         raise FileNotFoundError(
#             "Thermal CNN checkpoint not found:\n"
#             f"{THERMAL_CHECKPOINT}"
#         )


#     model = ThermalCNN()


#     checkpoint = torch.load(
#         THERMAL_CHECKPOINT,
#         map_location=device
#     )


#     model.load_state_dict(
#         checkpoint
#     )


#     model.to(device)

#     model.eval()


#     return model


# # ============================================================
# # PREDICT
# # ============================================================

# @torch.no_grad()
# def predict(
#     optical,
#     thermal_lr,
#     model_choice="Optical-Guided CNN",
#     device=None
# ):

#     if device is None:

#         device = DEVICE

#     device_str = str(device)

#     # --------------------------------------------------------
#     # Convert NumPy → Torch
#     # --------------------------------------------------------

#     optical_tensor = torch.as_tensor(
#         optical,
#         dtype=torch.float32,
#         device=device
#     )

#     thermal_tensor = torch.as_tensor(
#         thermal_lr,
#         dtype=torch.float32,
#         device=device
#     )


#     # --------------------------------------------------------
#     # Add batch dimension
#     # --------------------------------------------------------

#     if optical_tensor.ndim == 3:

#         optical_tensor = (
#             optical_tensor
#             .unsqueeze(0)
#         )


#     if thermal_tensor.ndim == 3:

#         thermal_tensor = (
#             thermal_tensor
#             .unsqueeze(0)
#         )


#     # --------------------------------------------------------
#     # MODEL SELECTION
#     # --------------------------------------------------------

#     if model_choice == "Thermal-Only CNN":

#         model = load_thermal_model(
#             device_str
#         )

#         prediction = model(
#             thermal_tensor
#         )


#     elif model_choice == "Optical-Guided CNN":

#         model = load_optical_guided_model(
#             device_str
#         )

#         prediction = model(
#             thermal_tensor,
#             optical_tensor
#         )


#     elif model_choice == "Bicubic Baseline":

#         prediction = torch.nn.functional.interpolate(
#             thermal_tensor,
#             size=(264, 264),
#             mode="bicubic",
#             align_corners=False
#         )


#     else:

#         raise ValueError(
#             f"Unknown model choice: {model_choice}"
#         )


#     return prediction














from pathlib import Path
import numpy as np


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "demo"
    / "sample_data"
)


# ============================================================
# GET SAMPLE IDS
# ============================================================

def get_sample_ids():

    if not DATA_ROOT.exists():

        raise FileNotFoundError(
            f"Demo data folder not found:\n{DATA_ROOT}"
        )

    sample_dirs = sorted(
        [
            p
            for p in DATA_ROOT.iterdir()
            if p.is_dir()
        ]
    )

    return [
        p.name
        for p in sample_dirs
    ]


# ============================================================
# LOAD SAMPLE
# ============================================================

def load_sample(sample_number):

    sample_ids = get_sample_ids()

    if len(sample_ids) == 0:

        raise RuntimeError(
            "No demo samples were found."
        )

    index = sample_number - 1

    if index < 0 or index >= len(sample_ids):

        raise IndexError(
            f"Sample {sample_number} does not exist."
        )

    sample_id = sample_ids[index]

    sample_dir = DATA_ROOT / sample_id


    # ========================================================
    # FILES
    # ========================================================

    optical_file = (
        sample_dir / "optical.npy"
    )

    thermal_lr_file = (
        sample_dir / "thermal_lr.npy"
    )

    thermal_hr_file = (
        sample_dir / "thermal_hr.npy"
    )


    # ========================================================
    # CHECK FILES
    # ========================================================

    for file in [
        optical_file,
        thermal_lr_file,
        thermal_hr_file
    ]:

        if not file.exists():

            raise FileNotFoundError(
                f"Required file not found:\n{file}"
            )


    # ========================================================
    # LOAD
    # ========================================================

    optical = np.load(
        optical_file
    ).astype(
        np.float32
    )

    thermal_lr = np.load(
        thermal_lr_file
    ).astype(
        np.float32
    )

    thermal_hr = np.load(
        thermal_hr_file
    ).astype(
        np.float32
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    if optical.shape != (
        7,
        264,
        264
    ):

        raise ValueError(
            f"Unexpected optical shape: "
            f"{optical.shape}. "
            f"Expected (7, 264, 264)."
        )


    if thermal_lr.shape != (
        2,
        132,
        132
    ):

        raise ValueError(
            f"Unexpected thermal LR shape: "
            f"{thermal_lr.shape}. "
            f"Expected (2, 132, 132)."
        )


    if thermal_hr.shape != (
        2,
        264,
        264
    ):

        raise ValueError(
            f"Unexpected thermal HR shape: "
            f"{thermal_hr.shape}. "
            f"Expected (2, 264, 264)."
        )


    return (
        optical,
        thermal_lr,
        thermal_hr
    )