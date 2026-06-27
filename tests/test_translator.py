"""测试翻译模块（不调用真实 API）"""
import pytest
from modules.translator import _validate


def test_validate_normal():
    assert _validate("hello") == "hello"


def test_validate_strips_whitespace():
    assert _validate("  hello  ") == "hello"


def test_validate_empty_raises():
    with pytest.raises(ValueError, match="不能为空"):
        _validate("")


def test_validate_whitespace_only_raises():
    with pytest.raises(ValueError, match="不能为空"):
        _validate("   ")
