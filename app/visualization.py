import numpy as np


def normalize_for_display(image):
    """
    Normalize an array to 0-1 for visualization.
    """
    image = np.asarray(image, dtype=np.float32)

    min_val = image.min()
    max_val = image.max()

    if max_val - min_val < 1e-8:
        return np.zeros_like(image)

    return (image - min_val) / (max_val - min_val)


def calculate_error(prediction, ground_truth):
    """
    Calculate absolute reconstruction error.
    """
    prediction = np.asarray(prediction)
    ground_truth = np.asarray(ground_truth)

    return np.abs(prediction - ground_truth)