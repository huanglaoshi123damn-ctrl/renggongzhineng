"""测试 HOG 特征提取"""
import numpy as np
from ml_models.feature_extraction import extract_hog_features


def test_hog_output_shape():
    imgs = np.random.rand(3, 64, 64).astype(np.float32)
    features = extract_hog_features(imgs)
    assert features.shape[0] == 3
    assert features.shape[1] == 1764


def test_hog_single_image():
    img = np.random.rand(64, 64).astype(np.float32)
    features = extract_hog_features([img])
    assert features.shape == (1, 1764)
