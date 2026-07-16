"""
模块概述：
本模块收集 `test/unit_test/common/test_apply_semi_auto_meta_data_filter.py` 的单元测试，围绕 `apply semi auto meta 数据 filter` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from common.metadata_utils import apply_meta_data_filter
from unittest.mock import MagicMock, AsyncMock, patch


@pytest.mark.asyncio
async def test_apply_meta_data_filter_semi_auto_key():
    """验证 `测试 apply meta 数据 filter semi auto key` 场景的行为与断言结果保持一致。"""
    meta_data_filter = {"method": "semi_auto", "semi_auto": ["key1", "key2"]}
    metas = {"key1": {"val1": ["doc1"]}, "key2": {"val2": ["doc2"]}}
    question = "find val1"

    chat_mdl = MagicMock()

    with patch("rag.prompts.generator.gen_meta_filter", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = {"conditions": [{"key": "key1", "op": "=", "value": "val1"}], "logic": "and"}

        doc_ids = await apply_meta_data_filter(meta_data_filter, metas, question, chat_mdl)
        assert doc_ids == ["doc1"]

        # 检查 该 是 默认 用于
        mock_gen.assert_called_once()
        args, kwargs = mock_gen.call_args
        assert kwargs["constraints"] == {}


@pytest.mark.asyncio
async def test_apply_meta_data_filter_semi_auto_key_and_operator():
    """验证 `测试 apply meta 数据 filter semi auto key 并且 operator` 场景的行为与断言结果保持一致。"""
    meta_data_filter = {"method": "semi_auto", "semi_auto": [{"key": "key1", "op": ">"}, "key2"]}
    metas = {"key1": {"10": ["doc1"]}, "key2": {"val2": ["doc2"]}}
    question = "find key1 > 5"

    chat_mdl = MagicMock()

    with patch("rag.prompts.generator.gen_meta_filter", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = {"conditions": [{"key": "key1", "op": ">", "value": "5"}], "logic": "and"}

        doc_ids = await apply_meta_data_filter(meta_data_filter, metas, question, chat_mdl)
        assert doc_ids == ["doc1"]

        # 检查 该 会 正确地
        mock_gen.assert_called_once()
        args, kwargs = mock_gen.call_args
        assert kwargs["constraints"] == {"key1": ">"}
