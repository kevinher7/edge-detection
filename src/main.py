# Load Image
# Preprocess
# Apply Kernel
# Output Resulting Image
import cv2
import numpy as np

from src.kernels import Kernel
from src.preprocessors.grayscale_filter import apply_grayscale_filter


sobel_x = np.array([[-2, 0, 1], [-2, 0, 2], [-1, 0, 1]])
output_path = "./src/outputs"


def run():
    image = cv2.imread("./src/images/flower.jpeg")

    gs_image = apply_grayscale_filter(image)
    cv2.imwrite(f"{output_path}/gray_scale_flower.jpeg", gs_image)

    sobel = Kernel(sobel_x)
    conv = sobel.convolute(gs_image)
    cv2.imwrite(f"{output_path}/sobel_x_convolution.jpeg", image)

    cv2.imshow("Convolution", conv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
