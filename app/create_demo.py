import numpy as np
import matplotlib.pyplot as plt

# Create dummy thermal-like data
thermal = np.random.rand(128, 128)

plt.imsave(
    "data/demo/thermal_demo.png",
    thermal,
    cmap="inferno"
)

# Create dummy optical-like RGB data
optical = np.random.rand(128, 128, 3)

plt.imsave(
    "data/demo/optical_demo.png",
    optical
)

print("Demo images created.")