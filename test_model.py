import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.load_sample import load_sample
from app.inference import predict


print("=" * 60)
print("THERMAL SUPER-RESOLUTION MODEL TEST")
print("=" * 60)


# Load demo sample
optical, thermal_lr, thermal_hr = load_sample(1)


print()
print("INPUT DATA")
print("-" * 60)

print("Optical     :", optical.shape)
print("Thermal LR  :", thermal_lr.shape)
print("Thermal HR  :", thermal_hr.shape)


# Run AI
print()
print("Running AI model...")


prediction = predict(
    optical,
    thermal_lr,
    device="cpu"
)


print()
print("OUTPUT")
print("-" * 60)

print("Prediction :", tuple(prediction.shape))


# Remove batch dimension
prediction_np = prediction.squeeze(0).cpu().numpy()


print()
print("Prediction NumPy shape:", prediction_np.shape)

print()
print("Expected shape:")
print("(2, 264, 264)")

print()
print("=" * 60)
print("MODEL TEST COMPLETED")
print("=" * 60)