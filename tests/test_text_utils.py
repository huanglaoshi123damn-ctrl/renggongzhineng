"""测试文本处理工具"""
from utils.text_utils import clean_text, contains_chinese, contains_english


def test_clean_text():
    assert clean_text("  hello   world  ") == "hello world"


def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_contains_chinese():
    assert contains_chinese("你好世界") is True
    assert contains_chinese("hello") is False
    assert contains_chinese("hello你好") is True


def test_contains_english():
    assert contains_english("hello") is True
    assert contains_english("你好") is False
