import numpy as np

GRAYSCALE_CONVERSION_VECTOR = np.array([0.299, 0.587, 0.114])


def apply_grayscale_filter(img: np.ndarray) -> np.ndarray:
    print(img.shape)
    print(GRAYSCALE_CONVERSION_VECTOR.shape)
    # return np.matmul(GRAYSCALE_CONVERSION_VECTOR, img)
