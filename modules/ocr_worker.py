"""模块2：OCR 子进程（独立运行）

此文件由 ocr.py 通过 subprocess 调用，不应被主进程直接 import。
用法：python ocr_worker.py <image_path>
"""
import sys
import json
import tempfile
import shutil
import os

_reader = None


def get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(['ch_sim', 'en'], gpu=False, verbose=False)
    return _reader


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "用法: python ocr_worker.py <image_path>"}))
        sys.exit(1)

    image_path = sys.argv[1]

    # 中文路径兼容：复制到临时英文路径
    tmp_path = None
    try:
        suffix = os.path.splitext(image_path)[1] or ".jpg"
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(tmp_fd)
        shutil.copy2(image_path, tmp_path)

        reader = get_reader()
        raw = reader.readtext(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    output = []
    for box, text, confidence in raw:
        output.append({
            "text": text,
            "confidence": round(confidence, 4),
            "box": [[int(p[0]), int(p[1])] for p in box],
        })

    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
