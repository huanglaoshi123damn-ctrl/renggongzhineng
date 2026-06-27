"""模块3：语音输入与识别

职责：接收音频文件或麦克风录音，输出识别出的文本。
工具：OpenAI Whisper
"""
import os
import tempfile

import numpy as np
import whisper

from config import WHISPER_MODEL_SIZE, SAMPLE_RATE, DEFAULT_RECORD_DURATION

_model = None


def _get_model():
    """懒加载 Whisper 模型（首次运行自动下载）"""
    global _model
    if _model is None:
        _model = whisper.load_model(WHISPER_MODEL_SIZE)
    return _model


def transcribe_audio(audio_path: str) -> str:
    """识别音频文件中的语音内容

    Args:
        audio_path: 音频文件路径（wav/mp3/m4a/flac）

    Returns:
        识别出的文本
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")

    model = _get_model()
    result = model.transcribe(audio_path, language="zh")
    return result["text"]


def transcribe_from_microphone(
    duration: int = DEFAULT_RECORD_DURATION,
    sample_rate: int = SAMPLE_RATE,
) -> str:
    """麦克风录音并识别

    Args:
        duration: 录音时长（秒）
        sample_rate: 采样率

    Returns:
        识别出的文本
    """
    try:
        import sounddevice as sd
        import scipy.io.wavfile as wav
    except ImportError:
        raise ImportError(
            "麦克风录音需要 sounddevice 和 scipy，请执行：pip install sounddevice scipy"
        )

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    audio_int16 = (audio.flatten() * 32767).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = f.name
        wav.write(temp_path, sample_rate, audio_int16)

    try:
        return transcribe_audio(temp_path)
    finally:
        os.unlink(temp_path)
