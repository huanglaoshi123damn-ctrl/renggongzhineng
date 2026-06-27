"""文本处理工具"""
import re


def clean_text(text: str) -> str:
    """去除多余空白、首尾空格"""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def contains_chinese(text: str) -> bool:
    """判断文本是否包含中文字符"""
    return bool(re.search(r"[一-鿿]", text))


def contains_english(text: str) -> bool:
    """判断文本是否包含英文字母"""
    return bool(re.search(r"[a-zA-Z]", text))


def extract_keywords(text: str) -> list[str]:
    """简单分词：中文按字，英文按空格"""
    tokens = []
    for char in text:
        if "一" <= char <= "鿿":
            tokens.append(char)
        elif char.isalnum():
            tokens.append(char)
    return tokens
