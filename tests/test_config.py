"""测试配置"""
from config import LABEL_MAP, LABEL_TO_INDEX


def test_label_map_count():
    assert len(LABEL_MAP) == 15


def test_label_to_index_reverse():
    for idx, char in LABEL_MAP.items():
        assert LABEL_TO_INDEX[char] == idx


def test_label_map_values():
    expected = ["零","一","二","三","四","五","六","七","八","九","十","百","千","万","亿"]
    for i, char in enumerate(expected):
        assert LABEL_MAP[i] == char
