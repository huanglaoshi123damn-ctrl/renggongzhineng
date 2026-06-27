"""模块1：手写汉字识别

职责：接收手写汉字图片，输出识别出的汉字字符。
方案：传统 ML（HOG + KNN/SVM/RF）和 CNN 两种路径。
"""
import numpy as np
import joblib
import tensorflow as tf

from config import (
    IMG_SIZE, LABEL_MAP,
    CNN_MODEL_PATH, SVM_MODEL_PATH, KNN_MODEL_PATH, RF_MODEL_PATH,
)
from utils.image_utils import preprocess_image
from ml_models.feature_extraction import extract_hog_features

_ML_MODEL_PATHS = {
    "svm": SVM_MODEL_PATH,
    "knn": KNN_MODEL_PATH,
    "rf":  RF_MODEL_PATH,
}


def predict_with_ml(image_path: str, model_type: str = "svm") -> str:
    """传统 ML 预测：HOG 特征 → 分类器

    Args:
        image_path: 图片路径
        model_type: "svm" / "knn" / "rf"

    Returns:
        识别出的汉字，如 "七"
    """
    if model_type not in _ML_MODEL_PATHS:
        raise ValueError(f"不支持的模型类型：{model_type}，可选 {list(_ML_MODEL_PATHS)}")

    img = preprocess_image(image_path, IMG_SIZE)
    hog_feat = extract_hog_features([img])
    model = joblib.load(_ML_MODEL_PATHS[model_type])
    pred_idx = int(model.predict(hog_feat)[0])
    return LABEL_MAP.get(pred_idx, "未知")


def predict_with_cnn(image_path: str) -> tuple[str, float]:
    """CNN 预测：图片 → 卷积网络分类

    Returns:
        (识别出的汉字, 置信度)
    """
    img = preprocess_image(image_path, IMG_SIZE)
    img_input = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    model = tf.keras.models.load_model(CNN_MODEL_PATH)
    pred = model.predict(img_input, verbose=0)
    label_idx = int(np.argmax(pred[0]))
    confidence = float(pred[0][label_idx])
    return LABEL_MAP.get(label_idx, "未知"), confidence
