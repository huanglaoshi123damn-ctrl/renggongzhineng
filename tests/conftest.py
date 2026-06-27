"""测试公共配置"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


@pytest.fixture
def sample_image_path():
    """从数据集返回一张测试图片路径"""
    import pandas as pd

    csv_path = "data/chinese_mnist/chinese_mnist.csv"
    if not os.path.exists(csv_path):
        pytest.skip("数据集未下载")

    df = pd.read_csv(csv_path)
    row = df.iloc[0]
    code = int(row['code'])
    path = f"data/chinese_mnist/data/data/input_{row['suite_id']}_{row['sample_id']}_{code}.jpg"
    if not os.path.exists(path):
        pytest.skip("数据集图片不存在")
    return path
