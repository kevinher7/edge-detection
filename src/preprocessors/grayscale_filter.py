import numpy as np

GRAYSCALE_CONVERSION_VECTOR = np.array([0.299, 0.587, 0.114])


def apply_grayscale_filter(img: np.ndarray) -> np.ndarray:
    # It needs to be uint8 to be displayed
    return np.dot(img[..., :3], GRAYSCALE_CONVERSION_VECTOR).astype(np.uint8)
