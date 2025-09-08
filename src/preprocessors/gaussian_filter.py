import numpy as np
from src.kernels.kernel import Kernel

gaussian_matrix = np.array([[1, 2, 1], [2, 10, 2], [1, 2, 1]], dtype=np.float32)

# Normalize the matrix for convolution
gaussian_matrix /= gaussian_matrix.sum()
gaussian_kernel = Kernel(gaussian_matrix)


def apply_gaussian_blur(image):
    return gaussian_kernel.convolute(image)


# TODO: Generate the gaussian kernel with this function
def generate_gaussian_distribution(mu, sigma):
    return
