# Load Image
# Preprocess
# Apply Kernel
# Output Resulting Image
import cv2

from src.preprocessors.grayscale_filter import apply_grayscale_filter


def run():
    image = cv2.imread("./src/images/flower.jpeg")
    gs_image = apply_grayscale_filter(image)
    print(image.shape)
    print(gs_image.shape)
