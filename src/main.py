# Load Image
# Preprocess
# Apply Kernel
# Output Resulting Image
import cv2

from src.preprocessors.grayscale_filter import apply_grayscale_filter


def run():
    image = cv2.imread("./src/images/flower.jpeg")
    print(apply_grayscale_filter(image))
