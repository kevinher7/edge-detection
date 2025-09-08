import numpy as np


class Kernel:
    def __init__(self, matrix):
        self.matrix = matrix

    def convolute(self, image):
        convolution = []
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                sub_image = image[i : i + 3, j : j + 3]
                if sub_image.shape != (3, 3):
                    convolution.append(
                        np.sum(
                            sub_image
                            * self.matrix[
                                0 : sub_image.shape[0], 0 : sub_image.shape[1]
                            ]
                        )
                    )

                    continue

                convolution.append(np.sum(image[i : i + 3, j : j + 3] * self.matrix))

        return np.array(convolution).reshape(image.shape).astype(np.uint8)
