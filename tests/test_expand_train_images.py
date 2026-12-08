import unittest

import numpy as np
from PIL import Image

from expand_train_images import augmentation_count, padded_canvas, transform_image, transform_parameters


class ImageExpansionTests(unittest.TestCase):
    def test_only_original_train_is_eligible(self):
        for split in ("val", "test"):
            self.assertEqual(augmentation_count({"split": split, "source": "manual", "kategori_5": "sus"}), 0)
        self.assertEqual(augmentation_count({"split": "train", "source": "offline_aug", "kategori_5": "sus"}), 0)
        self.assertEqual(augmentation_count({"split": "train", "source": "manual", "kategori_5": "major"}), 6)
        self.assertEqual(augmentation_count({"split": "train", "source": "manual", "kategori_5": "#"}), 10)

    def test_extreme_rotation_never_introduces_black_edges(self):
        for size in ((100, 100), (300, 60), (60, 300), (403, 302)):
            canvas, margin = padded_canvas(Image.new("RGB", size, "white"))
            for angle in (-12, 12):
                params = {"rotation_degrees": angle, "zoom": 1.04, "brightness": 1,
                          "contrast": 1, "gaussian_blur_radius": 0}
                result = transform_image(canvas, size, margin, params)
                self.assertGreaterEqual(np.asarray(result).min(), 254)

    def test_horizontal_orientation_is_preserved(self):
        gradient = np.zeros((80, 120, 3), dtype=np.uint8)
        gradient[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :] * 2
        canvas, margin = padded_canvas(Image.fromarray(gradient))
        result = transform_image(canvas, (120, 80), margin,
                                 {"rotation_degrees": 0, "zoom": 1.04, "brightness": 1,
                                  "contrast": 1, "gaussian_blur_radius": 0})
        pixels = np.asarray(result)
        self.assertLess(pixels[40, 20, 0], pixels[40, 100, 0])

    def test_parameters_are_reproducible_and_minority_blur_is_limited(self):
        parent = {"file_sha256": "sample", "kategori_5": "sus"}
        self.assertEqual(transform_parameters(parent, 3), transform_parameters(parent, 3))
        self.assertGreater(transform_parameters(parent, 3)["gaussian_blur_radius"], 0)
        self.assertEqual(transform_parameters(parent, 1)["gaussian_blur_radius"], 0)
        self.assertFalse(transform_parameters(parent, 3)["horizontal_flip"])


if __name__ == "__main__":
    unittest.main()
