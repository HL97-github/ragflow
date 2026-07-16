#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""
模块概述：
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_chunk_builder.py` 的单元测试，围绕 `分块 builder` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import MagicMock, patch
from rag.svr.task_executor_refactor.chunk_builder import (
    get_parser,
    run_chunking,
    extract_outline,
)
from test.unit_test.rag.svr.task_executor_refactor.conftest import make_task_context


class TestGetParser:
    """归类 `TestGetParser` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.parametrize(
        "parser_id",
        [
            "naive",
            "general",
            "table",
            "paper",
            "book",
            "picture",
            "audio",
            "email",
            "presentation",
            "manual",
            "laws",
            "qa",
            "resume",
            "one",
            "tag",
        ],
    )
    def test_get_parser_returns_non_none(self, parser_id):
        """验证 `测试 get parser 返回 non none` 场景的行为与断言结果保持一致。"""
        parser = get_parser(parser_id)
        assert parser is not None

    def test_get_parser_kg(self):
        """验证 `测试 get parser kg` 场景的行为与断言结果保持一致。"""
        from common.constants import ParserType

        parser = get_parser(ParserType.KG.value)
        assert parser is not None


class TestRunChunking:
    """归类 `TestRunChunking` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    async def test_run_chunking_success(self):
        """验证 `测试 运行 chunking success` 场景的行为与断言结果保持一致。"""
        ctx = make_task_context()

        mock_chunker = MagicMock()
        mock_chunker.chunk = MagicMock(return_value=[{"content_with_weight": "chunk1"}])

        with patch("rag.svr.task_executor_refactor.chunk_builder.thread_pool_exec") as mock_thread:
            mock_thread.return_value = [{"content_with_weight": "chunk1"}]
            result = await run_chunking(mock_chunker, b"binary", ctx)
            assert result is not None
            assert len(result) == 1

    @pytest.mark.asyncio
    async def test_run_chunking_with_parser_config(self):
        """验证 `测试 运行 chunking with parser config` 场景的行为与断言结果保持一致。"""
        ctx = make_task_context()
        ctx.raw_task = {"parser_config": {"chunk_token_num": 128}}

        mock_chunker = MagicMock()
        mock_chunker.chunk = MagicMock(return_value=[])

        with (
            patch("rag.svr.task_executor_refactor.chunk_builder.thread_pool_exec") as mock_thread,
            patch("rag.svr.task_executor_refactor.chunk_builder.merge_table_parser_config_from_kb") as mock_merge,
        ):
            mock_thread.return_value = []
            mock_merge.return_value = {"chunk_token_num": 128}
            await run_chunking(mock_chunker, b"binary", ctx)
            mock_merge.assert_called_once_with(ctx.raw_task)

    @pytest.mark.asyncio
    async def test_run_chunking_exception(self):
        """验证 `测试 运行 chunking exception` 场景的行为与断言结果保持一致。"""
        ctx = make_task_context()

        mock_chunker = MagicMock()
        mock_chunker.chunk = MagicMock(side_effect=Exception("Test error"))

        with patch("rag.svr.task_executor_refactor.chunk_builder.thread_pool_exec") as mock_thread:
            mock_thread.side_effect = Exception("Test error")
            with pytest.raises(Exception):
                await run_chunking(mock_chunker, b"binary", ctx)
            ctx.progress_cb.assert_called()


class TestExtractOutline:
    """归类 `TestExtractOutline` 相关的测试场景，便于集中阅读断言意图。"""

    @staticmethod
    def _ctx(recording_ctx=None, **overrides):
        """执行 `ctx` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        ctx = make_task_context(**overrides)
        ctx.recording_context = recording_ctx or MagicMock()
        return ctx

    @pytest.mark.asyncio
    async def test_extract_outline_with_data(self):
        """验证 `测试 extract outline with 数据` 场景的行为与断言结果保持一致。"""
        ctx = self._ctx()

        outline_data = [{"title": "Chapter 1", "page": 1}]
        cks = [{"__outline__": outline_data}]

        with patch("rag.svr.task_executor_refactor.chunk_builder.DocMetadataService") as mock_meta:
            mock_meta.get_document_metadata.return_value = {}
            mock_meta.update_document_metadata = MagicMock()
            await extract_outline(cks, ctx)
            ctx.recording_context.record.assert_called_with("outline_data", outline_data)
            assert "__outline__" not in cks[0]
            mock_meta.update_document_metadata.assert_called_once()

    @pytest.mark.asyncio
    async def test_extract_outline_without_data(self):
        """验证 `测试 extract outline 不依赖 数据` 场景的行为与断言结果保持一致。"""
        ctx = self._ctx()
        cks = [{"content_with_weight": "test"}]
        await extract_outline(cks, ctx)
        ctx.recording_context.record.assert_called_with("outline_data", None)

    @pytest.mark.asyncio
    async def test_extract_outline_empty_chunks(self):
        """验证 `测试 extract outline empty 分块` 场景的行为与断言结果保持一致。"""
        ctx = self._ctx()
        await extract_outline([], ctx)
        ctx.recording_context.record.assert_called_with("outline_data", None)

    @pytest.mark.asyncio
    async def test_extract_outline_with_write_interceptor(self):
        """验证 `测试 extract outline with write interceptor` 场景的行为与断言结果保持一致。"""
        ctx = self._ctx(write_interceptor=MagicMock())

        outline_data = [{"title": "Chapter 1", "page": 1}]
        cks = [{"__outline__": outline_data}]
        await extract_outline(cks, ctx)
        ctx.write_interceptor.intercept.assert_called_once_with("DocMetadataService.update_document_metadata")

    @pytest.mark.asyncio
    async def test_extract_outline_persistence_exception(self):
        """验证 `测试 extract outline persistence exception` 场景的行为与断言结果保持一致。"""
        ctx = self._ctx()

        outline_data = [{"title": "Chapter 1", "page": 1}]
        cks = [{"__outline__": outline_data}]

        with patch("rag.svr.task_executor_refactor.chunk_builder.DocMetadataService") as mock_meta:
            mock_meta.get_document_metadata.return_value = {}
            mock_meta.update_document_metadata.side_effect = Exception("DB error")
            await extract_outline(cks, ctx)
            ctx.recording_context.record.assert_called_with("outline_data", outline_data)
