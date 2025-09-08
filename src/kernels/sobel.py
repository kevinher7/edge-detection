import numpy as np


G_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
G_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])


class Sobel:
    def __init__(self):
        self.sobel_x = G_x
        self.sobel_y = G_y

    def convolute(self, image):
        # Approximate the gradient magnitude as absolute value sum
        g_convolution = []

        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                sub_image = image[i : i + 3, j : j + 3]
                if sub_image.shape != (3, 3):
                    g_convolution.append(
                        np.sum(
                            sub_image
                            * self.sobel_x[
                                0 : sub_image.shape[0], 0 : sub_image.shape[1]
                            ]
                        )
                        + np.sum(
                            sub_image
                            * self.sobel_y[
                                0 : sub_image.shape[0], 0 : sub_image.shape[1]
                            ]
                        )
                    )

                    continue

                g_convolution.append(
                    np.sum(image[i : i + 3, j : j + 3] * self.sobel_x)
                    + np.sum(image[i : i + 3, j : j + 3] * self.sobel_y)
                )

        return np.array(g_convolution).reshape(image.shape).astype(np.int8)
