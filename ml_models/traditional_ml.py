"""传统机器学习：KNN / SVM / 随机森林"""
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from config import SVM_MODEL_PATH, KNN_MODEL_PATH, RF_MODEL_PATH


def train_and_evaluate(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    save: bool = True,
) -> dict:
    """训练三种传统 ML 模型，返回评估结果

    Args:
        X_train/X_test: HOG 特征矩阵
        y_train/y_test: 标签数组
        save: 是否保存模型到文件

    Returns:
        {
            "KNN": {"model": ..., "accuracy": 0.9, "confusion_matrix": ..., "report": ...},
            "SVM": {...},
            "RF":  {...},
        }
    """
    classifiers = [
        ("KNN", KNeighborsClassifier(n_neighbors=5), KNN_MODEL_PATH),
        ("SVM", SVC(kernel="rbf", C=10, gamma="scale"), SVM_MODEL_PATH),
        ("RF",  RandomForestClassifier(n_estimators=100, random_state=42), RF_MODEL_PATH),
    ]

    results = {}
    for name, model, path in classifiers:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "report": classification_report(y_test, y_pred, zero_division=0),
        }

        if save:
            joblib.dump(model, path)

    return results
