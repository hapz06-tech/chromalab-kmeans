"""Regression tests for RGB quantization and compression metrics."""
import math
import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from color_quantization import compress_image, load_image


def encode(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class CompressionTests(unittest.TestCase):
    def test_exact_two_color_image(self):
        rgb = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        source = load_image(encode(Image.fromarray(rgb)))
        result = compress_image(source, 2)
        self.assertEqual(result.mse, 0)
        self.assertTrue(math.isinf(result.psnr_db))
        with Image.open(BytesIO(result.png)) as output:
            self.assertEqual(output.mode, "P")
            np.testing.assert_array_equal(np.asarray(output.convert("RGB")), rgb)

    def test_quantized_image_metrics_and_determinism(self):
        rgb = np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        source = load_image(encode(Image.fromarray(rgb)))
        result = compress_image(source, 8)
        self.assertLessEqual(len(result.palette), 8)
        self.assertGreater(result.mse, 0)
        with Image.open(BytesIO(result.png)) as output:
            self.assertEqual(output.size, (32, 32))
            self.assertEqual(output.mode, "P")
            quantized = np.asarray(output.convert("RGB"), dtype=np.float64)
        mse = np.mean((rgb.astype(np.float64) - quantized) ** 2)
        self.assertAlmostEqual(result.mse, mse)
        self.assertAlmostEqual(result.psnr_db, 10 * math.log10(255**2 / mse))
        self.assertAlmostEqual(result.compression_ratio, len(encode(Image.fromarray(rgb))) / len(result.png))
        self.assertEqual(compress_image(source, 8).png, result.png)

    def test_white_matte_for_transparency(self):
        source = load_image(encode(Image.new("RGBA", (1, 1), (0, 0, 0, 0))))
        np.testing.assert_array_equal(source.rgb[0, 0], [255, 255, 255])

    def test_invalid_input_and_k(self):
        with self.assertRaises(ValueError):
            load_image(b"not an image")
        source = load_image(encode(Image.new("RGB", (2, 2))))
        for k in (1, 257, True, 2.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                compress_image(source, k)


if __name__ == "__main__":
    unittest.main()

