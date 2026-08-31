import streamlit as st
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
import matplotlib.cm as cm
from scipy.ndimage import label
from skimage.metrics import structural_similarity as ssim

from app.load_sample import (
    load_sample,
    get_sample_ids
)

from app.inference import (
    predict
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Optical-Guided Thermal Super-Resolution",
    page_icon="🛰️",
    layout="wide"
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

SUMMARY_METRICS_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "metrics"
    / "summary_metrics.csv"
)

DEMO_DIR = (
    PROJECT_ROOT
    / "evaluation_results"
    / "demo_samples"
)

ERROR_DIR = (
    PROJECT_ROOT
    / "evaluation_results"
    / "error_maps"
)

HOTSPOT_DIR = (
    PROJECT_ROOT
    / "evaluation_results"
    / "hotspot_maps"
)

ZOOM_DIR = (
    PROJECT_ROOT
    / "evaluation_results"
    / "zoom_comparisons"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_display(image):
    image = np.asarray(image, dtype=np.float32)
    min_value = np.nanmin(image)
    max_value = np.nanmax(image)
    if max_value <= min_value:
        return np.zeros_like(image)
    image = (image - min_value) / (max_value - min_value)
    return np.clip(image, 0.0, 1.0)


def apply_colormap(image, cmap_name="inferno"):
    norm_img = normalize_display(image)
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    colored = cmap(norm_img)
    return colored[:, :, :3]  # Discard alpha channel, return RGB


def make_optical_rgb(optical):
    # 7-channel optical input: Band order assumed: R=2, G=1, B=0
    rgb = np.stack(
        [
            optical[2],
            optical[1],
            optical[0]
        ],
        axis=-1
    )
    return normalize_display(rgb)


def calculate_mae(prediction, target):
    return float(np.mean(np.abs(prediction - target)))


def calculate_rmse(prediction, target):
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def calculate_psnr(prediction, target):
    mse = np.mean((prediction - target) ** 2)
    if mse == 0:
        return 100.0
    return float(20 * np.log10(1.0 / np.sqrt(mse)))


def calculate_ssim(prediction, target):
    ssims = []
    # Calculate SSIM channel-by-channel and take the average
    for c in range(prediction.shape[0]):
        val = ssim(prediction[c], target[c], data_range=1.0)
        ssims.append(val)
    return float(np.mean(ssims))


def calculate_hotspots(prediction):
    thermal_map = np.mean(prediction, axis=0)
    threshold = np.percentile(thermal_map, 95)
    hotspot_mask = (thermal_map >= threshold)
    return thermal_map, hotspot_mask, threshold


def largest_connected_region(mask):
    labeled_array, num_features = label(mask)
    if num_features == 0:
        return 0
    unique, counts = np.unique(labeled_array, return_counts=True)
    if unique[0] == 0:
        counts = counts[1:]
    if len(counts) == 0:
        return 0
    return int(np.max(counts))


# ============================================================
# LOAD BENCHMARK METRICS
# ============================================================

@st.cache_data
def load_metrics():
    if not SUMMARY_METRICS_PATH.exists():
        return None
    return pd.read_csv(SUMMARY_METRICS_PATH)


summary_metrics = load_metrics()


# ============================================================
# HEADER
# ============================================================

st.title("🛰️ Optical-Guided Thermal Super-Resolution")
st.markdown(
    """
    ### Enhance thermal spatial detail using optical guidance

    The system combines low-resolution thermal observations
    with high-resolution optical information to reconstruct
    a higher-resolution thermal image.
    """
)
st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Controls")

# ------------------------------------------------------------
# SAMPLE SELECTION
# ------------------------------------------------------------
try:
    sample_ids = get_sample_ids()
except Exception as e:
    st.error(f"Dataset error: {e}")
    st.stop()

if len(sample_ids) == 0:
    st.error("No test samples found.")
    st.stop()

sample_options = {
    f"Sample {i + 1:03d} ({sample_id})": i + 1
    for i, sample_id in enumerate(sample_ids[:50])
}

selected_label = st.sidebar.selectbox(
    "Select Demo Sample",
    list(sample_options.keys())
)

sample_number = sample_options[selected_label]
current_sample_id = sample_ids[sample_number - 1]


#============================================================
# ------------------------------------------------------------
# DEMO CONFIGURATION
# ------------------------------------------------------------

st.sidebar.subheader("Demo Configuration")

st.sidebar.info(
    """
    **Reconstruction:** 2×  
    **Input:** 132 × 132 Thermal  
    **Output:** 264 × 264 Thermal  
    **Model:** Optical-Guided CNN
    """
)

model_choice = "Optical-Guided CNN"

st.sidebar.divider()

st.sidebar.info(
    "Select a sample and click **Run Thermal Reconstruction**."
)
# SESSION STATE CACHE INVALIDATION
# ============================================================
if (
    st.session_state.get("last_sample_id") != current_sample_id
    or st.session_state.get("last_model_choice") != model_choice
):
    for key in [
        "prediction", "bicubic", "ai_error", "bicubic_error",
        "demo_mae", "demo_rmse", "demo_psnr", "demo_ssim",
        "hotspot_mask", "hotspot_count", "largest_region", "model_used"
    ]:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["last_sample_id"] = current_sample_id
    st.session_state["last_model_choice"] = model_choice


# ============================================================
# LOAD SAMPLE
# ============================================================
try:
    optical, thermal_lr, thermal_hr = load_sample(sample_number)
except Exception as e:
    st.error(f"Could not load sample: {e}")
    st.stop()


# ============================================================
# INPUT DISPLAY
# ============================================================
st.header("1. Input")

col1, col2 = st.columns(2)

# ------------------------------------------------------------
# OPTICAL
# ------------------------------------------------------------
with col1:
    st.subheader(" Optical Guidance")
    optical_display = make_optical_rgb(optical)
    st.image(
        optical_display,
        caption=f"Optical Guidance (RGB representation) — {selected_label}",
        use_container_width=True
    )
    st.caption("7 optical channels are provided to the AI model.")

# ------------------------------------------------------------
# THERMAL LR
# ------------------------------------------------------------
with col2:
    st.subheader("Low-Resolution Thermal")
    st.image(
        apply_colormap(thermal_lr[0], "inferno"),
        caption="Thermal LR — Band 10 (Inferno Colormap) — 132 × 132",
        use_container_width=True
    )
    st.caption("Thermal input contains 2 channels: Band 10 and Band 11.")


# ============================================================
# GROUND TRUTH
# ============================================================
st.divider()
st.header("Ground Truth Thermal")
st.image(
    apply_colormap(thermal_hr[0], "inferno"),
    caption="High-Resolution Thermal Reference — Band 10 (Inferno Colormap) — 264 × 264",
    use_container_width=True
)


# ============================================================
# RUN BUTTON
# ============================================================
st.divider()

run_button = st.button(
    " Run Thermal Reconstruction",
    type="primary",
    use_container_width=True
)

if run_button:
    with st.spinner("Running reconstruction..."):
        try:
            # ------------------------------------------------
            # AI / BASELINE PREDICTION
            # ------------------------------------------------
            prediction_tensor = predict(
                optical,
                thermal_lr,
                model_choice=model_choice,
                device="cpu"  # CPU default for robust local web app execution
            )
            prediction = prediction_tensor.squeeze(0).detach().cpu().numpy()

            # ------------------------------------------------
            # BICUBIC BASELINE
            # ------------------------------------------------
            bicubic_tensor = torch.nn.functional.interpolate(
                torch.tensor(thermal_lr, dtype=torch.float32).unsqueeze(0),
                size=(264, 264),
                mode="bicubic",
                align_corners=False
            )
            bicubic = bicubic_tensor.squeeze(0).numpy()

            # ------------------------------------------------
            # ERRORS
            # ------------------------------------------------
            ai_error = np.abs(prediction[0] - thermal_hr[0])
            bicubic_error = np.abs(bicubic[0] - thermal_hr[0])

            # ------------------------------------------------
            # DEMO METRICS (MAE, RMSE, PSNR, SSIM)
            # ------------------------------------------------
            demo_mae = calculate_mae(prediction, thermal_hr)
            demo_rmse = calculate_rmse(prediction, thermal_hr)
            demo_psnr = calculate_psnr(prediction, thermal_hr)
            demo_ssim = calculate_ssim(prediction, thermal_hr)

            # ------------------------------------------------
            # HOTSPOT DETECTION
            # ------------------------------------------------
            thermal_map, hotspot_mask, threshold = calculate_hotspots(prediction)
            hotspot_count = int(hotspot_mask.sum())
            largest_region = largest_connected_region(hotspot_mask)

            # ------------------------------------------------
            # SAVE TO SESSION STATE
            # ------------------------------------------------
            st.session_state["prediction"] = prediction
            st.session_state["bicubic"] = bicubic
            st.session_state["ai_error"] = ai_error
            st.session_state["bicubic_error"] = bicubic_error
            st.session_state["demo_mae"] = demo_mae
            st.session_state["demo_rmse"] = demo_rmse
            st.session_state["demo_psnr"] = demo_psnr
            st.session_state["demo_ssim"] = demo_ssim
            st.session_state["hotspot_mask"] = hotspot_mask
            st.session_state["hotspot_count"] = hotspot_count
            st.session_state["largest_region"] = largest_region
            st.session_state["model_used"] = model_choice

            st.success("Thermal reconstruction completed!")
        except Exception as e:
            st.error(f"Model inference failed: {e}")


# ============================================================
# RESULTS DISPLAY
# ============================================================
if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    bicubic = st.session_state["bicubic"]
    ai_error = st.session_state["ai_error"]
    bicubic_error = st.session_state["bicubic_error"]

    st.divider()
    st.header("2. Reconstruction")
    st.caption(
        "Comparison between conventional bicubic interpolation, "
        "the selected AI model prediction, and the high-resolution thermal reference."
    )

    col1, col2, col3 = st.columns(3)

    # --------------------------------------------------------
    # BICUBIC
    # --------------------------------------------------------
    with col1:
        st.subheader("Bicubic")
        st.image(
            apply_colormap(bicubic[0], "inferno"),
            caption="Bicubic — Band 10 (Inferno) — 264 × 264",
            use_container_width=True
        )

    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------
    with col2:
        st.subheader("Optical-Guided CNN")
        st.image(
            apply_colormap(prediction[0], "inferno"),
            caption=f"{st.session_state['model_used']} — Band 10 (Inferno) — 264 × 264",
            use_container_width=True
        )

    # --------------------------------------------------------
    # GROUND TRUTH
    # --------------------------------------------------------
    with col3:
        st.subheader("Ground Truth")
        st.image(
            apply_colormap(thermal_hr[0], "inferno"),
            caption="Thermal HR — Band 10 (Inferno) — 264 × 264",
            use_container_width=True
        )

    # --------------------------------------------------------
    # QUANTITATIVE RESULTS
    # --------------------------------------------------------
    st.divider()
    st.header("3. Quantitative Results")
    st.caption("These values are dynamically calculated for the currently selected sample.")

    # --------------------------------------------------------
    # AI IMPROVEMENT OVER BICUBIC
    # --------------------------------------------------------
        # --------------------------------------------------------
    # AI IMPROVEMENT OVER BICUBIC
    # --------------------------------------------------------
    if st.session_state["model_used"] == "Optical-Guided CNN":

        st.subheader("AI Improvement over Bicubic")

        bicubic_mae = calculate_mae(bicubic, thermal_hr)
        bicubic_rmse = calculate_rmse(bicubic, thermal_hr)
        bicubic_psnr = calculate_psnr(bicubic, thermal_hr)
        bicubic_ssim = calculate_ssim(bicubic, thermal_hr)

        ai_mae = st.session_state["demo_mae"]
        ai_rmse = st.session_state["demo_rmse"]
        ai_psnr = st.session_state["demo_psnr"]
        ai_ssim = st.session_state["demo_ssim"]

        mae_improvement = (
            (bicubic_mae - ai_mae)
            / bicubic_mae
        ) * 100

        rmse_improvement = (
            (bicubic_rmse - ai_rmse)
            / bicubic_rmse
        ) * 100

        psnr_improvement = ai_psnr - bicubic_psnr
        ssim_improvement = ai_ssim - bicubic_ssim

        improvement_table = pd.DataFrame({
            "Metric": [
                "MAE ↓",
                "RMSE ↓",
                "PSNR ↑",
                "SSIM ↑"
            ],

            "Bicubic": [
                f"{bicubic_mae:.6f}",
                f"{bicubic_rmse:.6f}",
                f"{bicubic_psnr:.2f} dB",
                f"{bicubic_ssim:.6f}"
            ],

            "Optical-Guided CNN": [
                f"{ai_mae:.6f}",
                f"{ai_rmse:.6f}",
                f"{ai_psnr:.2f} dB",
                f"{ai_ssim:.6f}"
            ],

            "Improvement": [
                f"{mae_improvement:.1f}% lower",
                f"{rmse_improvement:.1f}% lower",
                f"+{psnr_improvement:.2f} dB",
                f"+{ssim_improvement:.6f}"
            ]
        })

        st.dataframe(
            improvement_table,
            use_container_width=True,
            hide_index=True
        )
# ============================================================
# BENCHMARK RESULTS (OVERALL TEST SET)
# ============================================================
if summary_metrics is not None:
    st.divider()
    st.header("6. Overall Test-Set Comparison")
    st.caption(
        "Performance evaluated on the held-out test set."
    )

    bicubic_rows = summary_metrics[summary_metrics["Model"] == "Bicubic"]
    thermal_rows = summary_metrics[summary_metrics["Model"] == "Thermal CNN"]
    guided_rows = summary_metrics[summary_metrics["Model"] == "Optical-Guided CNN"]

    if len(guided_rows) > 0:
        guided = guided_rows.iloc[0]
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Test MAE",
                f"{guided['MAE']:.6f}"
            )

        with col2:
            st.metric(
                "Test RMSE",
                f"{guided['RMSE']:.6f}"
            )

        with col3:
            st.metric(
                "Test PSNR",
                f"{guided['PSNR']:.4f} dB"
            )

        with col4:
            st.metric(
                "Test SSIM",
                f"{guided['SSIM']:.6f}"
            )

    st.subheader("⚖️ Model Comparison Table")
    display_columns = ["Model", "MAE", "RMSE", "PSNR", "SSIM"]
    st.dataframe(
        summary_metrics[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
