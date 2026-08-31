# 🛰️ Optical-Guided Thermal Super-Resolution

### ANALYTICA 2026 — PS26-056

> **A multimodal AI system that uses high-resolution optical imagery to guide the reconstruction of higher-resolution thermal imagery from low-resolution thermal observations.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-orange.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.62.0-red.svg)](https://streamlit.io/)

> 🚀 **[LIVE DEMO — optical-thermal-ai.streamlit.app](https://optical-thermal-ai.streamlit.app/)**
>
> **ANALYTICA 2026 • PS26-056**

---

## 🎯 Problem Statement — PS26-056

Thermal/infrared imagery is valuable for understanding temperature patterns, thermal anomalies, hotspots, infrastructure conditions, environmental changes, and other real-world phenomena. However, thermal observations can have substantially lower spatial resolution than corresponding optical imagery.

This creates a practical challenge:

> **How can useful fine-scale spatial thermal information be reconstructed from a spatially coarse thermal observation?**

Our solution addresses this challenge by combining:

- **Low-resolution thermal imagery** for thermal information
- **High-resolution optical imagery** for spatial guidance
- **Deep learning** for multimodal feature extraction and fusion
- **Super-resolution reconstruction** for generating a higher-resolution thermal representation
- **Quantitative and visual evaluation** to measure reconstruction quality

The objective is not to replace thermal information with optical information. Instead, optical imagery provides high-resolution spatial context that guides the reconstruction of thermal detail.

---

# 💡 Our Solution

We developed an **Optical-Guided Thermal Super-Resolution** pipeline.

```text
                 HIGH-RESOLUTION OPTICAL
                          │
                          ▼
                 ┌─────────────────┐
                 │ Optical Encoder │
                 └────────┬────────┘
                          │
                          │ Spatial Features
                          │
                          ▼
LOW-RESOLUTION ──► ┌─────────────────┐
THERMAL            │ Thermal Encoder │
                   └────────┬────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │ Feature Fusion│
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │ Reconstruction│
                    └───────┬───────┘
                            │
                            ▼
                 HIGH-RESOLUTION THERMAL
```

### Core idea

The optical modality contributes **high-resolution spatial structure**, while the thermal modality contributes **thermal-specific information**.

The model learns to combine these complementary representations and reconstruct a higher-resolution thermal output.

---

# 🛰️ Project at a Glance

```text
High-Resolution Optical
          +
Low-Resolution Thermal
          │
          ▼
   Multimodal CNN
   Feature Fusion
          │
          ▼
Thermal Super-Resolution
          │
          ▼
Visual + Quantitative
+ Hotspot Evaluation
```

### The project provides

- Optical-guided thermal reconstruction
- Thermal-only CNN baseline
- Bicubic interpolation baseline
- MAE / RMSE / PSNR / SSIM evaluation
- Error-map visualization
- Zoomed reconstruction comparisons
- Relative thermal hotspot analysis
- Overall test-set comparison
- Interactive Streamlit application
- Deployable online demo

---

# 🌐 Live Demo

## 🚀 Try the application

### **https://optical-thermal-ai.streamlit.app/**

The deployed Streamlit application provides an interactive demonstration of the complete pipeline without requiring users to install Python, PyTorch, or project dependencies locally.

### Local development

```text
http://localhost:8501
```

### Online deployment

```text
https://optical-thermal-ai.streamlit.app/
```

---

# 🎬 Live Demo Workflow

The deployed application follows a complete problem-to-result workflow.

## 1️⃣ Select Input

Choose one of the available demonstration samples.

The application displays:

- **Optical Guidance**
- **Low-Resolution Thermal**
- **Ground Truth Thermal**

---

## 2️⃣ Run Thermal Reconstruction

Click:

```text
🚀 Run Thermal Reconstruction
```

The trained model processes the optical and low-resolution thermal inputs and produces a higher-resolution thermal prediction.

---

## 3️⃣ Compare Reconstructions

The application provides visual comparisons between:

- **Bicubic**
- **AI Prediction**
- **Ground Truth**

This makes it possible to visually inspect the improvement produced by the learned reconstruction model.

---

## 4️⃣ Inspect Error Maps

The application provides spatial error analysis to identify where reconstruction errors occur.

The comparison includes:

- Bicubic error
- Thermal CNN error
- Optical-Guided CNN error

---

## 5️⃣ Evaluate Quantitatively

The application reports:

- **MAE**
- **RMSE**
- **PSNR**
- **SSIM**

These metrics provide objective measurements of reconstruction quality.

---

## 6️⃣ Analyze Thermal Hotspots

The application includes:

> **Relative Thermal Hotspot Analysis**

This provides an additional way to inspect important high-temperature regions rather than relying only on global image-quality metrics.

---

## 7️⃣ Compare the Overall Models

The application includes an overall comparison between:

```text
Bicubic
Thermal CNN
Optical-Guided CNN
```

This allows the proposed optical-guided approach to be evaluated against both a classical baseline and a thermal-only deep-learning baseline.

---

# 📐 Demonstration Configuration

The current prototype performs **2× thermal spatial super-resolution**.

| Component | Shape |
|---|---:|
| Optical input | `(7, 264, 264)` |
| Thermal LR | `(2, 132, 132)` |
| Thermal HR ground truth | `(2, 264, 264)` |
| Model prediction | `(2, 264, 264)` |

The reconstruction therefore follows:

```text
132 × 132 Thermal
        │
        │ 2× Super-Resolution
        ▼
264 × 264 Thermal
```

---

# 🧠 Model Architecture

The repository contains a modular multimodal CNN architecture.

## 1. Optical Encoder

File:

```text
src/models/optical_encoder.py
```

The optical encoder extracts spatially informative features from the seven-channel optical input.

These features can provide information such as:

- Edges
- Boundaries
- Spatial structure
- Texture
- Context

---

## 2. Thermal Encoder

File:

```text
src/models/thermal_encoder.py
```

The thermal encoder extracts thermal-specific representations from the low-resolution thermal input.

The objective is to retain thermal information while producing features that can be combined with optical features.

---

## 3. Feature Fusion

File:

```text
src/models/feature_fusion.py
```

The optical and thermal representations are fused into a multimodal representation.

```text
Optical Features
       │
       ├──────────┐
       │          │
       ▼          │
  Feature Fusion │
       ▲          │
       │          │
Thermal Features─┘
       │
       ▼
Fused Representation
```

---

## 4. Reconstruction

File:

```text
src/models/reconstruction.py
```

The fused representation is transformed into the final higher-resolution thermal prediction.

---

# 🆚 Three-Way Model Comparison

The project evaluates three approaches:

| Method | Description |
|---|---|
| **Bicubic** | Classical interpolation baseline |
| **Thermal CNN** | Deep-learning reconstruction using thermal information |
| **Optical-Guided CNN** | Proposed multimodal optical + thermal approach |

This comparison answers an important question:

> **Does adding high-resolution optical guidance improve thermal reconstruction compared with simply interpolating the thermal image or using a thermal-only CNN?**

---

# 📊 Evaluation Metrics

## MAE — Mean Absolute Error

Measures the average absolute difference between the reconstruction and the reference.

**Lower is better.**

---

## RMSE — Root Mean Square Error

Measures reconstruction error while giving greater weight to larger errors.

**Lower is better.**

---

## PSNR — Peak Signal-to-Noise Ratio

Measures reconstruction quality based on the relationship between signal and reconstruction error.

**Higher is better.**

---

## SSIM — Structural Similarity Index

Measures similarity of structural information between the reconstruction and the high-resolution reference.

**Higher is better.**

---

# 🔥 Thermal Hotspot Analysis

Global reconstruction metrics do not always tell the full story.

In thermal applications, localized high-temperature regions may be particularly important.

The prototype therefore includes:

> **Relative Thermal Hotspot Analysis**

The workflow is:

```text
Thermal Reconstruction
        ↓
Thermal Intensity Map
        ↓
High-Value Region Analysis
        ↓
Hotspot Visualization
```

This allows important thermal regions to be inspected alongside standard image-quality metrics.

---

# 🗺️ Error Analysis

The project generates spatial error maps for reconstruction analysis.

Example artifact structure:

```text
evaluation_results/
└── error_maps/
    ├── <sample>_Bicubic_error.png
    ├── <sample>_Thermal_CNN_error.png
    └── <sample>_Optical_Guided_CNN_error.png
```

Error maps help answer:

- Where does the model make errors?
- Where does optical guidance help?
- Where does bicubic interpolation fail?
- Are errors concentrated around spatial boundaries or thermal regions?

---

# 🔍 Visual Reconstruction Analysis

The repository contains visual evaluation artifacts including:

```text
evaluation_results/
├── demo_samples/
├── error_maps/
├── hotspot_maps/
└── zoom_comparisons/
```

These artifacts support comparison of:

- Bicubic reconstruction
- Thermal CNN reconstruction
- Optical-Guided CNN reconstruction
- Ground truth thermal imagery
- Reconstruction errors
- Thermal hotspots
- Zoomed regions of interest

---

# 📈 Evaluation Results

The current evaluation artifacts include a held-out test-set summary for the Optical-Guided CNN.

| Metric | Optical-Guided CNN |
|---|---:|
| **MAE ↓** | **0.001055** |
| **RMSE ↓** | **0.001423** |
| **PSNR ↑** | **57.2953 dB** |
| **SSIM ↑** | **0.999243** |

These values are provided as part of the project's stored evaluation results.

> **Note:** quantitative results should always be interpreted together with the dataset split, normalization, preprocessing, and evaluation methodology used to produce them.

---

# 📁 Demo Data

The current demonstration data is stored under:

```text
data/demo/sample_data/
```

Each sample contains:

```text
sample_001/
├── optical.npy
├── thermal_hr.npy
└── thermal_lr.npy
```

### File descriptions

| File | Description |
|---|---|
| `optical.npy` | High-resolution optical input |
| `thermal_lr.npy` | Low-resolution thermal observation |
| `thermal_hr.npy` | High-resolution thermal reference |

Current demonstration samples:

```text
sample_001
sample_002
sample_003
sample_004
sample_005
```

---

# 🧩 Model Checkpoints

The repository contains the model checkpoints required by the current application:

```text
models/
├── best_model.pth
├── optical_guided_cnn.pth
└── thermal_cnn.pth
```

| File | Role |
|---|---|
| `best_model.pth` | Best/selected model checkpoint |
| `optical_guided_cnn.pth` | Optical-guided CNN checkpoint |
| `thermal_cnn.pth` | Thermal-only CNN baseline checkpoint |

The model files should remain inside the `models/` directory because the application expects these relative paths.

---

# 🏗️ Repository Structure

```text
optical-guided-thermal-super-resolution/
│
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── test_model.py
│
├── app/
│   ├── __init__.py
│   ├── create_demo.py
│   ├── inference.py
│   ├── load_sample.py
│   ├── ui.py
│   ├── utils.py
│   └── visualization.py
│
├── data/
│   └── demo/
│       ├── optical_demo.png
│       ├── thermal_demo.png
│       └── sample_data/
│           ├── sample_001/
│           ├── sample_002/
│           ├── sample_003/
│           ├── sample_004/
│           └── sample_005/
│
├── models/
│   ├── best_model.pth
│   ├── optical_guided_cnn.pth
│   └── thermal_cnn.pth
│
├── src/
│   ├── __init__.py
│   └── models/
│       ├── __init__.py
│       ├── feature_fusion.py
│       ├── model.py
│       ├── optical_encoder.py
│       ├── reconstruction.py
│       └── thermal_encoder.py
│
└── evaluation_results/
    ├── checkpoints/
    ├── demo_samples/
    ├── error_maps/
    ├── hotspot_maps/
    ├── metrics/
    │   ├── all_metrics.csv
    │   └── summary_metrics.csv
    └── zoom_comparisons/
```

---

# ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| **Python 3.11** | Development/runtime environment |
| **PyTorch** | CNN architecture and inference |
| **NumPy** | Multidimensional array processing |
| **Pandas** | Metrics and tabular data |
| **SciPy** | Scientific/image-processing operations |
| **scikit-image** | Image-quality metrics |
| **Matplotlib** | Visualization |
| **Pillow** | Image handling |
| **Streamlit** | Interactive web application |

---

# 🧪 Installation

## 1. Clone the repository

```bash
git clone https://github.com/shrikantingle3319/optical-guided-thermal-super-resolution.git
cd optical-guided-thermal-super-resolution
```

---

## 2. Create a virtual environment

### Windows PowerShell

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Verify:

```powershell
python --version
```

Recommended:

```text
Python 3.11.x
```

---

## 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The repository pins the primary runtime dependencies required by the application.

---

# 🧪 Verify the Model

Before launching the web application, run:

```powershell
python test_model.py
```

A successful test should report output similar to:

```text
============================================================
THERMAL SUPER-RESOLUTION MODEL TEST
============================================================

INPUT DATA
------------------------------------------------------------
Optical     : (7, 264, 264)
Thermal LR  : (2, 132, 132)
Thermal HR  : (2, 264, 264)

Running AI model...

OUTPUT
------------------------------------------------------------
Prediction : (1, 2, 264, 264)

Prediction NumPy shape: (2, 264, 264)

Expected shape:
(2, 264, 264)

============================================================
MODEL TEST COMPLETED
============================================================
```

If this completes successfully, the local model setup and inference pipeline are functioning.

---

# 🚀 Run the Streamlit Application

With the virtual environment activated:

```powershell
streamlit run app.py
```

Streamlit will provide a local URL such as:

```text
http://localhost:8501
```

Open it in a browser.

---

# 🌐 Deployment

The project is deployed as a Streamlit application.

### Live application

**https://optical-thermal-ai.streamlit.app/**

### Deployment architecture

```text
GitHub Repository
       │
       ▼
Streamlit Hosting
       │
       ├── app.py
       ├── requirements.txt
       ├── models/
       ├── data/
       ├── src/
       └── app/
       │
       ▼
Public Streamlit Application
```

The GitHub repository is:

**https://github.com/shrikantingle3319/optical-guided-thermal-super-resolution**

---

# 🔄 Development Workflow

The recommended development cycle is:

```text
Modify code
    ↓
Run model test
    ↓
python test_model.py
    ↓
Run Streamlit
    ↓
Verify application
    ↓
git add .
    ↓
git commit
    ↓
git push
    ↓
Redeploy
```

Example:

```powershell
git add .
git commit -m "Update application"
git push
```

When the deployment is connected to the repository, pushed changes can trigger a new deployment depending on the hosting configuration.

---

# 🎯 PS26-056 Solution Mapping

The project maps the problem challenge to concrete technical components:

| Challenge | Implemented Solution |
|---|---|
| Low spatial resolution of thermal observations | Thermal super-resolution |
| High-resolution spatial information available from optical imagery | Optical guidance |
| Need to combine complementary modalities | Optical + thermal feature fusion |
| Need for learned reconstruction | CNN-based reconstruction |
| Need for measurable performance | MAE, RMSE, PSNR, SSIM |
| Need for a classical baseline | Bicubic interpolation |
| Need to measure optical-guidance benefit | Thermal CNN baseline |
| Need to inspect reconstruction failures | Error maps |
| Need to analyze important thermal regions | Hotspot analysis |
| Need for an accessible prototype | Streamlit application |
| Need for reproducible demonstration | Model checkpoints + demo data |

---

# 🌍 Potential Applications and Impact

The multimodal approach can be useful in scenarios where thermal imagery provides important temperature information but has lower spatial resolution than available optical imagery.

Potential application areas include:

### 🏭 Industrial Monitoring

Fine-scale visualization of thermal patterns around industrial assets.

### ⚡ Energy Infrastructure

Supporting thermal inspection and localized anomaly analysis.

### 🏙️ Urban Thermal Mapping

Improved spatial interpretation of thermal distributions across urban environments.

### 🌱 Environmental Monitoring

Enhanced visualization of spatial thermal variation.

### 🚨 Disaster Assessment

Supporting the identification and analysis of localized thermal anomalies.

### 🛰️ Remote Sensing

Combining complementary optical and thermal observations for improved thermal mapping.

---

# ⚠️ Limitations

This project is currently a **hackathon/research prototype**, not a production-grade thermal sensing system.

Important limitations include:

- Reconstruction quality depends on the quality and spatial alignment of optical and thermal observations.
- Optical imagery provides spatial guidance but cannot create physically measured thermal information that is absent from the thermal observation.
- Demonstration data is limited compared with a production-scale remote-sensing deployment.
- Metrics depend on preprocessing, normalization, dataset split, and evaluation methodology.
- Thermal hotspot interpretation depends on sensor characteristics, calibration, normalization, environmental conditions, and application-specific thresholds.
- CPU inference may be slower than GPU inference for larger workloads.
- Real-world deployment would require additional validation against independent datasets and sensor conditions.

---

# 🔮 Future Roadmap

## Near-Term

- Improve UI explainability
- Add interactive image comparison
- Improve metric visualization
- Add stronger dataset and experiment metadata
- Add robust input validation
- Expand the demonstration dataset

## Model Improvements

- Attention-based optical-thermal fusion
- Multi-scale reconstruction
- Transformer-based architectures
- Improved reconstruction losses
- Uncertainty estimation
- Improved optical-thermal registration
- Better generalization across geographic and environmental conditions

## Deployment Improvements

- GPU-accelerated inference
- Batch processing
- Larger-scale data ingestion
- Geospatial visualization
- Automated thermal anomaly detection
- Production API architecture

---

# 🔬 Reproducibility

A complete local demonstration can be reproduced using:

```powershell
git clone https://github.com/shrikantingle3319/optical-guided-thermal-super-resolution.git

cd optical-guided-thermal-super-resolution

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

python test_model.py

streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

For the hosted version:

```text
https://optical-thermal-ai.streamlit.app/
```

---

# 📊 Evaluation Artifacts

Pre-generated evaluation artifacts are available under:

```text
evaluation_results/
```

including:

```text
evaluation_results/
├── checkpoints/
├── demo_samples/
├── error_maps/
├── hotspot_maps/
├── metrics/
└── zoom_comparisons/
```

The metrics directory contains:

```text
all_metrics.csv
summary_metrics.csv
```

These artifacts support quantitative comparison and visual analysis.

---

# 👥 Team / Hackathon Context

Developed collaboratively as an **ANALYTICA 2026 hackathon project** for **PS26-056**.

The project combines:

- Deep learning
- Computer vision
- Multimodal feature fusion
- Thermal imaging
- Optical imagery
- Image-quality assessment
- Thermal hotspot analysis
- Interactive visualization
- Web-based deployment

---

# 📜 License

This repository is intended primarily for educational, research, and hackathon use.

Before broader redistribution or commercial deployment, verify the licensing and attribution requirements of:

- Source datasets
- Pretrained/model weights
- Third-party libraries
- External imagery
- Other project dependencies

---

# 🔗 Important Links

### 🚀 Live Demo

**https://optical-thermal-ai.streamlit.app/**

### 💻 GitHub Repository

**https://github.com/shrikantingle3319/optical-guided-thermal-super-resolution**

### 🏆 ANALYTICA 2026 — Problem Statements

**https://analytica-2026.vercel.app/problem-statements**

---

# 🚀 Quick Start

```powershell
git clone https://github.com/shrikantingle3319/optical-guided-thermal-super-resolution.git

cd optical-guided-thermal-super-resolution

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

python test_model.py

streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

Or try the deployed application directly:

### 🌐 https://optical-thermal-ai.streamlit.app/

---

# 🛰️ Optical + Thermal → High-Resolution Thermal

### Turning complementary multimodal observations into a more spatially detailed thermal representation.

**ANALYTICA 2026 • PS26-056**
