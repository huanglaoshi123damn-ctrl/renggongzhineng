"""特征提取：HOG 特征"""
import numpy as np
from skimage.feature import hog


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    """对一批灰度图片提取 HOG 特征

    Args:
        images: shape (N, H, W)，值域 [0, 1] 的 float32

    Returns:
        shape (N, feature_dim) 的特征矩阵
    """
    features = []
    for img in images:
        img_uint8 = (img * 255).astype(np.uint8)
        feat = hog(
            img_uint8,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True,
        )
        features.append(feat)
    return np.array(features)
