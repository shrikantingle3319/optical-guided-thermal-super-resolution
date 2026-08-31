from pathlib import Path

import torch
import streamlit as st

from src.models.model import ThermalCNN, OpticalGuidedCNN


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

OPTICAL_GUIDED_CHECKPOINT = MODEL_DIR / "optical_guided_cnn.pth"
THERMAL_CHECKPOINT = MODEL_DIR / "thermal_cnn.pth"


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD OPTICAL-GUIDED MODEL
# ============================================================

@st.cache_resource
def load_optical_guided_model(device_str):

    device = torch.device(device_str)

    if not OPTICAL_GUIDED_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Optical-guided model not found:\n"
            f"{OPTICAL_GUIDED_CHECKPOINT}"
        )

    model = OpticalGuidedCNN()

    checkpoint = torch.load(
        OPTICAL_GUIDED_CHECKPOINT,
        map_location=device
    )

    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model


# ============================================================
# LOAD THERMAL-ONLY MODEL
# ============================================================

@st.cache_resource
def load_thermal_model(device_str):

    device = torch.device(device_str)

    if not THERMAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Thermal CNN model not found:\n"
            f"{THERMAL_CHECKPOINT}"
        )

    model = ThermalCNN()

    checkpoint = torch.load(
        THERMAL_CHECKPOINT,
        map_location=device
    )

    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model


# ============================================================
# PREDICTION
# ============================================================

@torch.no_grad()
def predict(
    optical,
    thermal_lr,
    model_choice="Optical-Guided CNN",
    device=None
):

    if device is None:
        device = DEVICE

    device = torch.device(device)

    # --------------------------------------------------------
    # NumPy → Torch
    # --------------------------------------------------------

    optical_tensor = torch.as_tensor(
        optical,
        dtype=torch.float32,
        device=device
    )

    thermal_tensor = torch.as_tensor(
        thermal_lr,
        dtype=torch.float32,
        device=device
    )

    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    if optical_tensor.ndim == 3:
        optical_tensor = optical_tensor.unsqueeze(0)

    if thermal_tensor.ndim == 3:
        thermal_tensor = thermal_tensor.unsqueeze(0)

    # --------------------------------------------------------
    # MODEL SELECTION
    # --------------------------------------------------------

    if model_choice == "Thermal-Only CNN":

        model = load_thermal_model(
            str(device)
        )

        prediction = model(
            thermal_tensor
        )

    elif model_choice == "Optical-Guided CNN":

        model = load_optical_guided_model(
            str(device)
        )

        prediction = model(
            thermal_tensor,
            optical_tensor
        )

    elif model_choice == "Bicubic Baseline":

        prediction = torch.nn.functional.interpolate(
            thermal_tensor,
            size=(264, 264),
            mode="bicubic",
            align_corners=False
        )

    else:

        raise ValueError(
            f"Unknown model choice: {model_choice}"
        )

    return prediction