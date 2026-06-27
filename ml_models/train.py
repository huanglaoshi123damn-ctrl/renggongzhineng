"""统一训练脚本

用法：python ml_models/train.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from config import DATASET_DIR, DATASET_CSV, TEST_RATIO, CNN_EPOCHS, CNN_BATCH_SIZE, LABEL_MAP, MAX_PER_CLASS
from utils.image_utils import preprocess_image
from ml_models.feature_extraction import extract_hog_features
from ml_models.traditional_ml import train_and_evaluate
from ml_models.cnn_model import prepare_cnn_data, train_cnn

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset():
    """加载 Chinese MNIST 数据集"""
    df = pd.read_csv(DATASET_CSV)
    images, labels = [], []
    per_class_count = {i: 0 for i in range(15)}

    for _, row in df.iterrows():
        code = int(row["code"])
        label = code - 1  # 1-15 → 0-14

        if per_class_count[label] >= MAX_PER_CLASS:
            continue

        suite_id = row["suite_id"]
        sample_id = row["sample_id"]
        img_path = os.path.join(DATASET_DIR, "data", "data", f"input_{suite_id}_{sample_id}_{code}.jpg")
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        img = (img / 255.0).astype(np.float32)
        images.append(img)
        labels.append(label)
        per_class_count[label] += 1

    return np.array(images), np.array(labels)


def main():
    print("=" * 50)
    print("加载数据集...")
    images, labels = load_dataset()
    print(f"共加载 {len(images)} 张图片，{len(np.unique(labels))} 个类别")

    # 划分
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=TEST_RATIO, random_state=42, stratify=labels
    )
    print(f"训练集：{len(X_train)}，测试集：{len(X_test)}")

    # ---- 传统 ML ----
    print("\n" + "=" * 50)
    print("提取 HOG 特征...")
    X_train_hog = extract_hog_features(X_train)
    X_test_hog = extract_hog_features(X_test)

    print("训练传统 ML 模型...")
    ml_results = train_and_evaluate(X_train_hog, X_test_hog, y_train, y_test)

    for name, res in ml_results.items():
        print(f"\n{name} 准确率：{res['accuracy']:.4f}")
        print(res["confusion_matrix"])

    # ---- CNN ----
    print("\n" + "=" * 50)
    print("训练 CNN...")
    X_train_cnn, X_test_cnn = prepare_cnn_data(X_train, X_test)
    model, history = train_cnn(X_train_cnn, y_train, X_test_cnn, y_test)

    y_pred = np.argmax(model.predict(X_test_cnn), axis=1)
    cnn_acc = accuracy_score(y_test, y_pred)
    print(f"\nCNN 准确率：{cnn_acc:.4f}")
    print(confusion_matrix(y_test, y_pred))

    print("\n训练完成！模型已保存到 ml_models/saved_models/")


if __name__ == "__main__":
    main()
