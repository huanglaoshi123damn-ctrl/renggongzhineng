"""测试图像预处理工具"""
import numpy as np
from utils.image_utils import preprocess_image, normalize


def test_preprocess_image_shape(sample_image_path):
    img = preprocess_image(sample_image_path, size=64)
    assert img.shape == (64, 64)


def test_preprocess_image_dtype(sample_image_path):
    img = preprocess_image(sample_image_path)
    assert img.dtype == np.float32


def test_preprocess_image_range(sample_image_path):
    img = preprocess_image(sample_image_path)
    assert img.min() >= 0.0
    assert img.max() <= 1.0


def test_normalize():
    img = np.array([[0, 128, 255]], dtype=np.uint8)
    result = normalize(img)
    assert result.dtype == np.float32
    assert abs(result[0, 0] - 0.0) < 1e-6
    assert abs(result[0, 2] - 1.0) < 1e-6
