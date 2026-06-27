"""模块2：图片文字 OCR（主进程接口）

职责：接收任意图片，通过子进程调用 PaddleOCR，返回识别结果。
设计：主进程只做 subprocess 调用，避免 PaddlePaddle 与 TensorFlow 的依赖冲突。
"""
import subprocess
import sys
import json


def recognize_text(image_path: str) -> list[dict]:
    """识别图片中的文字，返回结构化结果。

    Args:
        image_path: 图片路径

    Returns:
        [{"text": "Hello", "confidence": 0.98, "box": [[x1,y1],...]}, ...]
    """
    try:
        result = subprocess.run(
            [sys.executable, "modules/ocr_worker.py", image_path],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(f"OCR 子进程错误：{result.stderr}")
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("OCR 识别超时（30秒）")
    except json.JSONDecodeError:
        raise RuntimeError("OCR 返回结果解析失败")


def get_plain_text(image_path: str) -> str:
    """只返回拼接后的纯文本"""
    items = recognize_text(image_path)
    return " ".join(item["text"] for item in items)
