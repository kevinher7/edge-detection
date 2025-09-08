import cv2

from src.kernels.sobel import Sobel
from src.preprocessors.gaussian_filter import apply_gaussian_blur
from src.preprocessors.grayscale_filter import apply_grayscale_filter


output_path = "./src/outputs"


def run():
    image = cv2.imread("./src/images/flower.jpeg")

    gs_image = apply_grayscale_filter(image)
    cv2.imwrite(f"{output_path}/gray_scale_flower.jpeg", gs_image)

    gs_blur_image = apply_gaussian_blur(gs_image)
    cv2.imwrite(f"{output_path}/gray_scale_blured_flower.jpeg", gs_blur_image)

    sobel = Sobel()
    sobel_conv = sobel.convolute(gs_blur_image)

    cv2.imwrite(f"{output_path}/sobel_blur_convolution.jpeg", sobel_conv)
    cv2.imshow("Convolution", sobel_conv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
