"""模块4：大语言模型翻译润色

职责：接收文本，调用通义千问 API 完成翻译 / 纠错 / 润色 / 商务优化。
"""
import os
import time
import requests

from config import (
    DASHSCOPE_API_KEY,
    DASHSCOPE_API_URL,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
    LLM_MAX_RETRIES,
)

# ============================================================
# 提示词模板
# ============================================================
PROMPT_TEMPLATES = {
    "translate": "请将以下中文翻译成自然准确的英文，只输出翻译结果，不要添加解释：\n{text}",
    "correct":   "请检查以下英文句子的语法错误并纠正，只输出纠正后的句子，不要添加解释：\n{text}",
    "polish":    "请将以下英文表达润色得更地道自然，只输出润色后的句子，不要添加解释：\n{text}",
    "business":  "请将以下内容改写为正式的商务邮件英文风格，只输出改写后的文本，不要添加解释：\n{text}",
}


# ============================================================
# 底层 API 调用
# ============================================================
def call_llm(prompt: str) -> str:
    """调用通义千问 API，带指数退避重试"""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("未设置 DASHSCOPE_API_KEY 环境变量")

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json",
    }
    data = {
        "model": LLM_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
    }

    last_error = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            resp = requests.post(
                DASHSCOPE_API_URL, json=data, headers=headers, timeout=LLM_TIMEOUT
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except requests.exceptions.Timeout:
            last_error = "API 请求超时"
        except requests.exceptions.HTTPError:
            last_error = f"API 返回 {resp.status_code}"
            if resp.status_code != 429:
                break
        except (KeyError, IndexError):
            last_error = "API 返回格式异常"
            break

        if attempt < LLM_MAX_RETRIES - 1:
            time.sleep(2 ** attempt)

    raise RuntimeError(f"API 调用失败（重试 {LLM_MAX_RETRIES} 次）：{last_error}")


# ============================================================
# 四种任务
# ============================================================
def _validate(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("输入文本不能为空")
    return text


def translate(text: str) -> str:
    """中文 → 英文翻译"""
    return call_llm(PROMPT_TEMPLATES["translate"].format(text=_validate(text)))


def correct_grammar(text: str) -> str:
    """英文语法纠错"""
    return call_llm(PROMPT_TEMPLATES["correct"].format(text=_validate(text)))


def polish(text: str) -> str:
    """英文表达润色"""
    return call_llm(PROMPT_TEMPLATES["polish"].format(text=_validate(text)))


def business_optimize(text: str) -> str:
    """商务英文优化"""
    return call_llm(PROMPT_TEMPLATES["business"].format(text=_validate(text)))


# ============================================================
# 任务分发表（供 app.py 使用）
# ============================================================
TASK_MAP: dict[str, callable] = {
    "翻译":     translate,
    "语法纠错": correct_grammar,
    "表达润色": polish,
    "商务优化": business_optimize,
}
