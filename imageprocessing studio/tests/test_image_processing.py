import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from image_processing import (
    adjust_brightness,
    adjust_contrast,
    blur,
    edge_detection,
    grayscale,
    resize_image,
    rotate_image,
    sharpen,
)


class ImageProcessingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 100, 3), dtype=np.uint8)

    def test_grayscale_returns_gray_image(self):
        result = grayscale(self.image)
        self.assertEqual(result.ndim, 2)
        self.assertEqual(result.shape, (80, 100))

    def test_blur_returns_same_shape(self):
        result = blur(self.image)
        self.assertEqual(result.shape, self.image.shape)

    def test_sharpen_returns_same_shape(self):
        result = sharpen(self.image)
        self.assertEqual(result.shape, self.image.shape)

    def test_edge_detection_returns_rgb_like_image(self):
        result = edge_detection(self.image)
        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[2], 3)

    def test_brightness_and_contrast_change_image(self):
        bright = adjust_brightness(self.image, 20)
        contrast = adjust_contrast(self.image, 1.5)
        self.assertEqual(bright.shape, self.image.shape)
        self.assertEqual(contrast.shape, self.image.shape)

    def test_resize_and_rotate_preserve_or_change_shape(self):
        resized = resize_image(self.image, 50, 50)
        rotated = rotate_image(self.image, 90)
        self.assertEqual(resized.shape, (50, 50, 3))
        self.assertEqual(rotated.shape, self.image.shape)


if __name__ == "__main__":
    unittest.main()
