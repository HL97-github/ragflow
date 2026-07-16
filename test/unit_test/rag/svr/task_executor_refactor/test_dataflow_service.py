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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_dataflow_service.py` 的单元测试，围绕 `dataflow 服务` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from rag.svr.task_executor_refactor.dataflow_service import DataflowService


class TestDataflowServiceRunDataflow:
    """归类 `TestDataflowServiceRunDataflow` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    @patch("rag.svr.task_executor_refactor.dataflow_service.PipelineOperationLogService")
    async def test_run_dataflow_dsl_not_found(self, mock_pipeline_log, mock_canvas, task_context):
        """验证 `测试 运行 dataflow dsl 不 found` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        mock_canvas.get_by_id.return_value = (False, None)

        service = DataflowService(ctx=task_context)
        with pytest.raises(AssertionError, match="User pipeline not found"):
            await service.run_dataflow()

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.dataflow_service.Pipeline")
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    async def test_run_dataflow_empty_chunks(self, mock_canvas, mock_pipeline_class, task_context):
        """验证 `测试 运行 dataflow empty 分块` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(return_value={})
        mock_pipeline_class.return_value = mock_pipeline

        with patch.object(DataflowService, "_record_pipeline_log"):
            service = DataflowService(ctx=task_context)
            await service.run_dataflow()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("output_key", ["chunks", "json"])
    @patch("rag.svr.task_executor_refactor.dataflow_service.Pipeline")
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    async def test_run_dataflow_with_output_type(self, mock_canvas, mock_pipeline_class, task_context, output_key):
        """验证 `测试 运行 dataflow with output 类型` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        task_context._task["tenant_id"] = "tenant_test"
        task_context._task["kb_id"] = "kb_test"
        task_context._task["doc_id"] = "doc_test"
        task_context._task["name"] = "test.pdf"
        task_context._write_interceptor = None

        mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
        data = {output_key: [{"text": "content", "content_with_weight": "content"}]}
        data["embedding_token_consumption"] = 5
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(return_value=data)
        mock_pipeline_class.return_value = mock_pipeline

        with (
            patch.object(DataflowService, "_embed_chunks", new_callable=AsyncMock, return_value=(data[output_key], 5)),
            patch.object(DataflowService, "_insert_chunks", new_callable=AsyncMock, return_value=True),
            patch.object(DataflowService, "_update_document_metadata"),
            patch.object(DataflowService, "_record_pipeline_log"),
            patch("api.db.services.document_service.DocumentService.increment_chunk_num"),
        ):
            service = DataflowService(ctx=task_context)
            await service.run_dataflow()
            DataflowService._insert_chunks.assert_called_once()

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.dataflow_service.Pipeline")
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    async def test_run_dataflow_embedding_failure(self, mock_canvas, mock_pipeline_class, task_context):
        """验证 `测试 运行 dataflow Embedding failure` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        task_context._task["name"] = "test.pdf"
        task_context._write_interceptor = None

        mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
        chunks = {
            "chunks": [
                {"text": "Hello"},
            ],
            "embedding_token_consumption": 1,
        }
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(return_value=chunks)
        mock_pipeline_class.return_value = mock_pipeline

        with patch.object(DataflowService, "_embed_chunks", new_callable=AsyncMock, return_value=(None, 0)), patch.object(DataflowService, "_record_pipeline_log"):
            service = DataflowService(ctx=task_context)
            await service.run_dataflow()
            service._record_pipeline_log.assert_called()

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.dataflow_service.Pipeline")
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    async def test_run_dataflow_with_billing_hook_success(self, mock_canvas, mock_pipeline_class, task_context):
        """验证 `测试 运行 dataflow with billing hook success` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        task_context._task["tenant_id"] = "tenant_test"
        task_context._task["kb_id"] = "kb_test"
        task_context._task["doc_id"] = "doc_test"
        task_context._task["name"] = "test.pdf"
        task_context._write_interceptor = None

        mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
        chunks = {
            "chunks": [
                {"text": "Hello"},
            ],
            "embedding_token_consumption": 1,
        }
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(return_value=chunks)
        mock_pipeline_class.return_value = mock_pipeline

        billing_hook = MagicMock()
        billing_hook.on_pipeline_success = AsyncMock()
        billing_hook.on_pipeline_error = AsyncMock()

        with (
            patch.object(DataflowService, "_embed_chunks", new_callable=AsyncMock, return_value=(chunks["chunks"], 1)),
            patch.object(DataflowService, "_insert_chunks", new_callable=AsyncMock, return_value=True),
            patch.object(DataflowService, "_update_document_metadata"),
            patch.object(DataflowService, "_record_pipeline_log"),
            patch("api.db.services.document_service.DocumentService.increment_chunk_num"),
        ):
            service = DataflowService(ctx=task_context, billing_hook=billing_hook)
            await service.run_dataflow()
            billing_hook.on_pipeline_success.assert_called_once()
            billing_hook.on_pipeline_error.assert_not_called()

    @pytest.mark.asyncio
    @patch("rag.svr.task_executor_refactor.dataflow_service.Pipeline")
    @patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService")
    async def test_run_dataflow_with_billing_hook_error(self, mock_canvas, mock_pipeline_class, task_context):
        """验证 `测试 运行 dataflow with billing hook 错误` 场景的行为与断言结果保持一致。"""
        task_context._task["task_type"] = "dataflow"
        task_context._task["dataflow_id"] = "dataflow_test"
        task_context._task["name"] = "test.pdf"
        task_context._write_interceptor = None

        mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
        mock_pipeline = MagicMock()
        mock_pipeline.run = AsyncMock(side_effect=Exception("Pipeline failure"))
        mock_pipeline_class.return_value = mock_pipeline

        billing_hook = MagicMock()
        billing_hook.on_pipeline_success = AsyncMock()
        billing_hook.on_pipeline_error = AsyncMock()

        service = DataflowService(ctx=task_context, billing_hook=billing_hook)
        with pytest.raises(Exception, match="Pipeline failure"):
            await service.run_dataflow()

        billing_hook.on_pipeline_error.assert_called_once()
        billing_hook.on_pipeline_success.assert_not_called()


class TestDataflowServiceNormalizeChunks:
    """归类 `TestDataflowServiceNormalizeChunks` 相关的测试场景，便于集中阅读断言意图。"""

    def test_normalize_chunks_from_chunks_key(self):
        """验证 `测试 normalize 分块 从 分块 key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"chunks": [{"a": 1}]})
        assert result == [{"a": 1}]

    def test_normalize_chunks_from_json_key(self):
        """验证 `测试 normalize 分块 从 json key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"json": [{"a": 1}]})
        assert result == [{"a": 1}]

    def test_normalize_chunks_from_markdown_key(self):
        """验证 `测试 normalize 分块 从 markdown key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"markdown": "# Title"})
        assert result == [{"text": ["# Title"]}]

    def test_normalize_chunks_from_text_key(self):
        """验证 `测试 normalize 分块 从 文本 key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"text": "plain text"})
        assert result == [{"text": ["plain text"]}]

    def test_normalize_chunks_from_html_key(self):
        """验证 `测试 normalize 分块 从 html key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"html": "<p>content</p>"})
        assert result == [{"text": ["<p>content</p>"]}]

    def test_normalize_chunks_unknown_key(self):
        """验证 `测试 normalize 分块 unknown key` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"unknown": "data"})
        assert result == []

    def test_normalize_chunks_empty_markdown(self):
        """验证 `测试 normalize 分块 empty markdown` 场景的行为与断言结果保持一致。"""
        result = DataflowService._normalize_chunks({"markdown": ""})
        assert result == []

    def test_normalize_chunks_preserves_deepcopy(self):
        """验证 `测试 normalize 分块 preserves deepcopy` 场景的行为与断言结果保持一致。"""
        input_data = {"chunks": [{"key": "value"}]}
        result = DataflowService._normalize_chunks(input_data)
        result[0]["key"] = "modified"
        assert input_data["chunks"][0]["key"] == "value"


class TestDataflowServiceGetOutputType:
    """归类 `TestDataflowServiceGetOutputType` 相关的测试场景，便于集中阅读断言意图。"""

    def test_get_output_type_chunks(self):
        """验证 `测试 get output 类型 分块` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({"chunks": []}) == "chunks"

    def test_get_output_type_json(self):
        """验证 `测试 get output 类型 json` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({"json": []}) == "json"

    def test_get_output_type_markdown(self):
        """验证 `测试 get output 类型 markdown` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({"markdown": ""}) == "markdown"

    def test_get_output_type_text(self):
        """验证 `测试 get output 类型 文本` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({"text": ""}) == "text"

    def test_get_output_type_html(self):
        """验证 `测试 get output 类型 html` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({"html": ""}) == "html"

    def test_get_output_type_empty(self):
        """验证 `测试 get output 类型 empty` 场景的行为与断言结果保持一致。"""
        assert DataflowService._get_output_type({}) == "empty"


class TestDataflowServiceProcessChunks:
    """归类 `TestDataflowServiceProcessChunks` 相关的测试场景，便于集中阅读断言意图。"""

    def test_process_chunks_adds_doc_id_and_kb_id(self, task_context):
        """验证 `测试 process 分块 adds doc id 并且 kb id` 场景的行为与断言结果保持一致。"""
        task_context._task["doc_id"] = "doc_123"
        task_context._task["kb_id"] = "kb_456"
        task_context._task["name"] = "test.pdf"
        chunks = [{"text": "content"}]
        DataflowService._process_chunks(DataflowService(ctx=task_context), chunks)
        assert chunks[0]["doc_id"] == "doc_123"
        assert "kb_id" in chunks[0]
        assert "content_with_weight" in chunks[0]
        assert "text" not in chunks[0]

    def test_process_chunks_generates_id(self, task_context):
        """验证 `测试 process 分块 generates id` 场景的行为与断言结果保持一致。"""
        task_context._task["doc_id"] = "doc_123"
        task_context._task["kb_id"] = "kb_456"
        task_context._task["name"] = "test.pdf"
        chunks = [{"text": "content"}]
        DataflowService._process_chunks(DataflowService(ctx=task_context), chunks)
        assert "id" in chunks[0]

    def test_process_chunks_questions_field(self, task_context):
        """验证 `测试 process 分块 questions field` 场景的行为与断言结果保持一致。"""
        task_context._task["doc_id"] = "doc_123"
        task_context._task["kb_id"] = "kb_456"
        task_context._task["name"] = "test.pdf"
        chunks = [{"text": "content", "questions": "Q1\nQ2"}]
        DataflowService._process_chunks(DataflowService(ctx=task_context), chunks)
        assert "questions" not in chunks[0]
        assert "question_kwd" in chunks[0]

    def test_process_chunks_summary_field(self, task_context):
        """验证 `测试 process 分块 summary field` 场景的行为与断言结果保持一致。"""
        task_context._task["doc_id"] = "doc_123"
        task_context._task["kb_id"] = "kb_456"
        task_context._task["name"] = "test.pdf"
        chunks = [{"text": "content", "summary": "summary text"}]
        DataflowService._process_chunks(DataflowService(ctx=task_context), chunks)
        assert "summary" not in chunks[0]
        assert "content_ltks" in chunks[0]

    def test_process_chunks_metadata_field(self, task_context):
        """验证 `测试 process 分块 metadata field` 场景的行为与断言结果保持一致。"""
        task_context._task["doc_id"] = "doc_123"
        task_context._task["kb_id"] = "kb_456"
        task_context._task["name"] = "test.pdf"
        chunks = [{"text": "content", "metadata": {"key": "val"}}]
        metadata = DataflowService._process_chunks(DataflowService(ctx=task_context), chunks)
        assert "metadata" not in chunks[0]
        assert "key" in metadata


class TestDataflowServiceInit:
    """归类 `TestDataflowServiceInit` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("rag.svr.task_executor_refactor.dataflow_service.settings")
    def test_init_with_custom_batch_sizes(self, mock_settings):
        """验证 `测试 init with custom 批量 sizes` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        service = DataflowService(ctx=ctx, embedding_batch_size=64, doc_bulk_size=50)
        assert service._embedding_batch_size == 64
        assert service._doc_bulk_size == 50

    @patch("rag.svr.task_executor_refactor.dataflow_service.settings")
    def test_init_with_default_sizes(self, mock_settings):
        """验证 `测试 init with 默认 sizes` 场景的行为与断言结果保持一致。"""
        mock_settings.EMBEDDING_BATCH_SIZE = 32
        mock_settings.DOC_BULK_SIZE = 100
        ctx = MagicMock()
        service = DataflowService(ctx=ctx)
        assert service._embedding_batch_size == 32
        assert service._doc_bulk_size == 100

    def test_init_stores_context_and_hook(self):
        """验证 `测试 init stores 上下文 并且 hook` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        hook = MagicMock()
        service = DataflowService(ctx=ctx, billing_hook=hook)
        assert service._task_context is ctx
        assert service._billing_hook is hook


class TestDataflowServiceLoadDsl:
    """归类 `TestDataflowServiceLoadDsl` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    async def test_load_dsl_for_dataflow_task_type_returns_unchanged_id(self):
        """验证 `测试 加载 dsl 用于 dataflow task 类型 返回 unchanged id` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        ctx.task_type = "dataflow"
        dataflow_id = "original_dataflow_id"

        with patch("rag.svr.task_executor_refactor.dataflow_service.UserCanvasService") as mock_canvas:
            mock_canvas.get_by_id.return_value = (True, MagicMock(dsl='{"id": "test"}'))
            service = DataflowService(ctx=ctx)

            dsl, corrected_id = await service._load_dsl(dataflow_id)

            assert dsl == '{"id": "test"}'
            assert corrected_id == "original_dataflow_id"
            mock_canvas.get_by_id.assert_called_once_with(dataflow_id)

    @pytest.mark.asyncio
    async def test_load_dsl_for_pipeline_log_task_type_returns_corrected_id(self):
        """验证 `测试 加载 dsl 用于 pipeline log task 类型 返回 corrected id` 场景的行为与断言结果保持一致。"""
        ctx = MagicMock()
        ctx.task_type = "raptor"
        dataflow_id = "pipeline_log_id"

        with patch("rag.svr.task_executor_refactor.dataflow_service.PipelineOperationLogService") as mock_log:
            mock_log_instance = MagicMock()
            mock_log_instance.dsl = '{"id": "test_pipeline"}'
            mock_log_instance.pipeline_id = "corrected_pipeline_id"
            mock_log.get_by_id.return_value = (True, mock_log_instance)

            service = DataflowService(ctx=ctx)

            dsl, corrected_id = await service._load_dsl(dataflow_id)

            assert dsl == '{"id": "test_pipeline"}'
            assert corrected_id == "corrected_pipeline_id"
            mock_log.get_by_id.assert_called_once_with(dataflow_id)
