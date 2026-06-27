"""CNN 卷积神经网络模型"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMG_SIZE, CNN_NUM_CLASSES, CNN_EPOCHS, CNN_BATCH_SIZE, CNN_MODEL_PATH


def build_cnn_model(
    input_shape: tuple = (IMG_SIZE, IMG_SIZE, 1),
    num_classes: int = CNN_NUM_CLASSES,
) -> tf.keras.Model:
    """构建轻量卷积神经网络

    结构：
        Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
        → Flatten → Dense(128) → Dropout(0.5) → Dense(15, softmax)
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prepare_cnn_data(X_train: np.ndarray, X_test: np.ndarray):
    """将 (N, 64, 64) 的图片 reshape 为 (N, 64, 64, 1)"""
    return (
        X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1),
        X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1),
    )


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """训练 CNN 并保存模型

    Returns:
        (model, history)
    """
    model = build_cnn_model()
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=1,
    )
    model.save(CNN_MODEL_PATH)
    return model, history
