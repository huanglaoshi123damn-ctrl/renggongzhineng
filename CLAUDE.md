# CLAUDE.md — 人工智能大作业·选题二

## 行为规则

- 直接给结论和代码，不解释废话，不科普背景
- 默认选最简单可实现的方案，优先标准库/成熟框架
- 代码必须可运行，不写伪代码
- 不确定时给最可能可行方案，不追求理论完美

## 技术栈

- Python 3.10+, TensorFlow/Keras, scikit-learn, EasyOCR, Whisper, Streamlit, 通义千问API (DashScope)
- EasyOCR 单独安装（`pip install easyocr`），避免与 TensorFlow 的 CUDA 冲突

## 项目结构

```
大作业/
├── app.py                    # Streamlit 主界面（streamlit run app.py）
├── config.py                 # 全局配置（API Key、路径、参数）
├── requirements.txt
├── .env.example
├── modules/
│   ├── __init__.py           # 导出所有模块公共接口
│   ├── handwritten.py        # 模块1：手写汉字识别（CNN + KNN/SVM/RF）
│   ├── ocr.py                # 模块2：图片OCR 主进程接口
│   ├── ocr_worker.py         # 模块2：OCR 子进程（隔离 EasyOCR）
│   ├── speech.py             # 模块3：Whisper 语音识别
│   └── translator.py         # 模块4：DashScope API 翻译润色
├── ml_models/
│   ├── __init__.py           # 导出 extract_hog_features, build_cnn_model, train_cnn, train_and_evaluate
│   ├── feature_extraction.py # HOG 特征提取（输出 1764 维）
│   ├── traditional_ml.py     # KNN/SVM/RF 训练评估
│   ├── cnn_model.py          # CNN 定义与训练
│   ├── train.py              # 统一训练脚本（python -m ml_models.train）
│   └── saved_models/         # cnn_model.keras, svm_model.pkl, knn_model.pkl, rf_model.pkl
├── utils/
│   ├── __init__.py           # 导出 preprocess_image, preprocess_for_ocr, clean_text, extract_keywords
│   ├── image_utils.py        # 图像预处理
│   └── text_utils.py         # 文本处理
├── prompts/                  # 4 套提示词模板（参考用，实际代码在 translator.py 内联）
│   ├── translate.txt
│   ├── correct.txt
│   ├── polish.txt
│   └── business.txt
├── tests/                    # 单元测试（pytest）
│   ├── conftest.py           # sample_image_path fixture
│   ├── test_config.py
│   ├── test_image_utils.py
│   ├── test_feature_extraction.py
│   ├── test_text_utils.py
│   └── test_translator.py
├── data/
│   ├── chinese_mnist/        # Chinese MNIST 数据集（Kaggle: gpreda/chinese-mnist）
│   │   ├── chinese_mnist.csv
│   │   └── data/data/        # ~15,000 张 JPG 图片
│   └── test_images/          # 测试图片
└── docs/                     # 方案设计 + 架构设计 + 实施计划
```

## 模块接口（核心）

```python
# handwritten.py
predict_with_ml(image_path: str, model_type: str = "svm") -> str       # 传统ML预测，返回汉字
predict_with_cnn(image_path: str) -> tuple[str, float]                  # CNN预测，返回(汉字, 置信度)

# ocr.py
recognize_text(image_path: str) -> list[dict]   # [{"text": str, "confidence": float, "box": [[x,y]...]}]
get_plain_text(image_path: str) -> str

# speech.py
transcribe_audio(audio_path: str) -> str                                # 音频文件识别
transcribe_from_microphone(duration: int = 5, sample_rate: int = 16000) -> str  # 麦克风录音

# translator.py
call_llm(prompt: str) -> str                    # 底层 DashScope API 调用（指数退避重试）
translate(text: str) -> str                     # 中译英
correct_grammar(text: str) -> str               # 英文语法纠错
polish(text: str) -> str                        # 英文表达润色
business_optimize(text: str) -> str             # 商务英语优化
TASK_MAP = {"翻译": translate, "语法纠错": correct_grammar, "表达润色": polish, "商务优化": business_optimize}
```

## config.py 关键配置

```python
# DashScope API
DASHSCOPE_API_KEY    # 从 .env 加载
DASHSCOPE_API_URL    # "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
LLM_MODEL_NAME       # "qwen-turbo"
LLM_TEMPERATURE      # 0.7
LLM_TIMEOUT          # 30s
LLM_MAX_RETRIES      # 3

# 模型路径
CNN_MODEL_PATH       # "ml_models/saved_models/cnn_model.keras"
SVM_MODEL_PATH       # "ml_models/saved_models/svm_model.pkl"
KNN_MODEL_PATH       # "ml_models/saved_models/knn_model.pkl"
RF_MODEL_PATH        # "ml_models/saved_models/rf_model.pkl"

# 图像参数
IMG_SIZE             # 64（64×64 灰度图）
GRAYSCALE            # True

# 数据集
DATASET_DIR          # "data/chinese_mnist"
MAX_PER_CLASS        # 100
TEST_RATIO           # 0.2

# CNN 训练
CNN_EPOCHS           # 25
CNN_BATCH_SIZE       # 32
CNN_NUM_CLASSES      # 15

# Whisper
WHISPER_MODEL_SIZE   # "base"
SAMPLE_RATE          # 16000
DEFAULT_RECORD_DURATION  # 5s

# 标签映射（15 类中文数字）
LABEL_MAP            # {0:"零", 1:"一", 2:"二", ..., 14:"亿"}
LABEL_TO_INDEX       # 反向映射
```

## 关键规则

- 所有参数从 `config.py` 导入，不硬编码
- OCR 必须通过 `subprocess` 调用 `ocr_worker.py`，隔离 EasyOCR 与 TensorFlow 的 CUDA 冲突
- `ocr_worker.py` 处理中文路径：复制到临时英文路径后再识别
- CNN 模型保存为 `.keras` 格式（TF 2.10+）
- Whisper 模块级单例懒加载（`_model = None`）
- Whisper 依赖 ffmpeg，需单独安装：`winget install ffmpeg`
- 通义千问 API 在 `.env` 中配置 `DASHSCOPE_API_KEY`
- `prompts/` 目录下的模板文件仅作参考，实际提示词硬编码在 `translator.py` 的 `PROMPT_TEMPLATES` 字典中
- Chinese MNIST 数据集从 Kaggle（gpreda/chinese-mnist）下载到 `data/chinese_mnist/`
- HOG 特征参数：9 方向、8×8 像素/cell、2×2 cells/block，输出 1764 维
- 代码已全部写完，实施按 `docs/实施计划.md` 执行
