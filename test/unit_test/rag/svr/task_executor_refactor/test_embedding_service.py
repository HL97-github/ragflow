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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_embedding_service.py` 的单元测试，围绕 `Embedding 服务` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from rag.svr.task_executor_refactor.embedding_service import EmbeddingService


class TestEmbeddingServiceInit:
    """归类 `TestEmbeddingServiceInit` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("rag.svr.task_executor_refactor.embedding_service.settings")
    def test_init_with_default_batch_size(self, mock_settings):
        """验证 `测试 init with 默认 批量 size` 场景的行为与断言结果保持一致。"""
        mock_settings.EMBEDDING_BATCH_SIZE = 32
        ctx = MagicMock()
        service = EmbeddingService(ctx=ctx)
        assert service._embedding_batch_size == 32

    @patch("rag.svr.task_executor_refactor.embedding_service.settings")
    def test_init_with_custom_batch_size(self, mock_settings):
        """验证 `测试 init with custom 批量 size` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=64)
        assert service._embedding_batch_size == 64

    def test_init_stores_task_context(self):
        """验证 `测试 init stores task 上下文` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        service = EmbeddingService(ctx=ctx)
        assert service._task_context is ctx


class TestEmbeddingServiceEmbedChunks:
    """归类 `TestEmbeddingServiceEmbedChunks` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_basic(self, mock_thread_pool):
        """验证 `测试 embed 分块 basic` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 10)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "Content1"},
        ]
        tk_count, vector_size = await service.embed_chunks(docs, model)

        assert tk_count > 0
        assert vector_size == 2
        assert "q_2_vec" in docs[0]

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_uses_embedding_utils(self, mock_thread_pool):
        """验证 `测试 embed 分块 使用 Embedding utils` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 10)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "Content1"},
        ]
        await service.embed_chunks(docs, model)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        mock_thread_pool.assert_called()

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_with_title_content_combination(self, mock_thread_pool):
        """验证 `测试 embed 分块 with title content combination` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 10)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "Content1"},
        ]
        _, vector_size = await service.embed_chunks(docs, model, parser_config={"filename_embd_weight": 0.5})

        assert vector_size == 2

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_handles_long_text(self, mock_thread_pool):
        """验证 `测试 embed 分块 handles long 文本` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 10)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "a" * 200},
        ]
        tk_count, vector_size = await service.embed_chunks(docs, model)

        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        assert tk_count > 0
        assert vector_size == 2
        assert "q_2_vec" in docs[0]

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_empty_docs(self, mock_thread_pool):
        """验证 `测试 embed 分块 empty docs` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx)
        model = MagicMock()
        model.max_length = 100

        tk_count, vector_size = await service.embed_chunks([], model)

        assert tk_count == 0
        assert vector_size == 0

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_no_title(self, mock_thread_pool):
        """验证 `测试 embed 分块 没有 title` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[3.0, 4.0]]), 5)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [{"content_with_weight": "Content only, no title"}]
        tk_count, vector_size = await service.embed_chunks(docs, model)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert vector_size == 2
        assert "q_2_vec" in docs[0]

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_title_weight_zero(self, mock_thread_pool):
        """验证 `测试 embed 分块 title weight zero` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 5)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [{"docnm_kwd": "Title1", "content_with_weight": "Content1"}]
        _, vector_size = await service.embed_chunks(docs, model, parser_config={"filename_embd_weight": 0.0})

        assert vector_size == 2

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_title_weight_one(self, mock_thread_pool):
        """验证 `测试 embed 分块 title weight 一次` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.return_value = (np.array([[1.0, 2.0]]), 5)
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [{"docnm_kwd": "Title1", "content_with_weight": "Content1"}]
        _, vector_size = await service.embed_chunks(docs, model, parser_config={"filename_embd_weight": 1.0})

        assert vector_size == 2

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_encode_failure_propagates(self, mock_thread_pool):
        """验证 `测试 embed 分块 encode failure propagates` 场景的行为与断言结果保持一致。"""
        mock_thread_pool.side_effect = RuntimeError("embedding service unavailable")
        ctx = MagicMock()
        ctx.progress_cb = None
        ctx.embed_limiter = AsyncMockLimiter()
        service = EmbeddingService(ctx=ctx, embedding_batch_size=10)
        model = MagicMock()
        model.max_length = 100

        docs = [{"docnm_kwd": "Title1", "content_with_weight": "Content1"}]
        with pytest.raises(RuntimeError, match="embedding service unavailable"):
            await service.embed_chunks(docs, model)

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.embedding_service.thread_pool_exec", new_callable=AsyncMock)
    async def test_embed_chunks_multiple_batches(self, mock_thread_pool):
        """验证 `测试 embed 分块 multiple 分批` 场景的行为与断言结果保持一致。"""

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        def side_effect(func, texts, *args, **kw):
            """执行 `side effect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            n = len(texts) if isinstance(texts, list) else 1
            return np.random.rand(n, 2).astype(np.float32), 10 * n

        mock_thread_pool.side_effect = side_effect
        ctx = MagicMock()
        ctx.progress_cb = MagicMock()
        ctx.embed_limiter = AsyncMockLimiter()
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        service = EmbeddingService(ctx=ctx, embedding_batch_size=2)
        model = MagicMock()
        model.max_length = 100

        docs = [{"docnm_kwd": f"Title{i}", "content_with_weight": f"Content{i}"} for i in range(5)]
        _, vector_size = await service.embed_chunks(docs, model)

        assert mock_thread_pool.call_count == 4
        assert vector_size > 0


# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
from test.unit_test.rag.svr.task_executor_refactor.conftest import AsyncMockLimiter
