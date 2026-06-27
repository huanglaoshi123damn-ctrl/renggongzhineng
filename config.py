"""全局配置"""
import os
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# 通义千问 API
# ============================================================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
LLM_MODEL_NAME = "qwen-turbo"
LLM_TEMPERATURE = 0.7
LLM_TIMEOUT = 30          # 秒
LLM_MAX_RETRIES = 3

# ============================================================
# 模型文件路径
# ============================================================
CNN_MODEL_PATH   = "ml_models/saved_models/cnn_model.keras"
SVM_MODEL_PATH   = "ml_models/saved_models/svm_model.pkl"
KNN_MODEL_PATH   = "ml_models/saved_models/knn_model.pkl"
RF_MODEL_PATH    = "ml_models/saved_models/rf_model.pkl"

# ============================================================
# 图像参数
# ============================================================
IMG_SIZE = 64              # 手写识别统一尺寸 64×64
GRAYSCALE = True

# ============================================================
# 数据集
# ============================================================
DATASET_DIR   = "data/chinese_mnist"
DATASET_CSV   = "data/chinese_mnist/chinese_mnist.csv"
TEST_IMG_DIR  = "data/test_images"
MAX_PER_CLASS = 100        # 每类最多使用图片数
TEST_RATIO    = 0.2        # 测试集比例

# ============================================================
# CNN 训练参数
# ============================================================
CNN_EPOCHS     = 25
CNN_BATCH_SIZE = 32
CNN_NUM_CLASSES = 15

# ============================================================
# Whisper
# ============================================================
WHISPER_MODEL_SIZE = "base"   # tiny / base / small / medium
SAMPLE_RATE = 16000
DEFAULT_RECORD_DURATION = 5   # 秒

# ============================================================
# 标签映射
# ============================================================
LABEL_MAP = {
    0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
    5: "五", 6: "六", 7: "七", 8: "八", 9: "九",
    10: "十", 11: "百", 12: "千", 13: "万", 14: "亿"
}
LABEL_TO_INDEX = {v: k for k, v in LABEL_MAP.items()}
