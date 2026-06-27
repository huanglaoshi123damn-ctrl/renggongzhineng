"""图像预处理工具"""
import cv2
import numpy as np
from config import IMG_SIZE


def read_image(path: str, grayscale: bool = True) -> np.ndarray:
    """读取图片，返回 numpy 数组"""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    return img


def preprocess_image(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """手写识别预处理：灰度 → 缩放 → 归一化 → 返回 float32 [0,1]"""
    img = read_image(path, grayscale=True)
    img = cv2.resize(img, (size, size))
    return (img / 255.0).astype(np.float32)


def preprocess_for_ocr(path: str) -> np.ndarray:
    """OCR 预处理：灰度 → 自适应二值化 → 中值去噪"""
    img = read_image(path, grayscale=False)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2,
    )
    return cv2.medianBlur(binary, 3)


def normalize(img: np.ndarray) -> np.ndarray:
    """归一化到 [0, 1]"""
    return (img / 255.0).astype(np.float32)
