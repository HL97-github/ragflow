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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_raptor_service.py` 的单元测试，围绕 `raptor 服务` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from rag.svr.task_executor_refactor.raptor_service import RaptorService
from test.unit_test.rag.svr.task_executor_refactor.conftest import make_task_context


# =============================================================================
# 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
# =============================================================================


class TestRaptorServiceInit:
    """归类 `TestRaptorServiceInit` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_stores_task_context(self, mock_raptor_context):
        """验证 `测试 init stores task 上下文` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        assert svc._task_context is mock_raptor_context

    def test_init_uses_provided_kb_id(self, mock_raptor_context):
        """验证 `测试 init 使用 provided kb id` 场景的行为与断言结果保持一致。"""
        mock_raptor_context.kb_id = "custom_kb"
        svc = RaptorService(mock_raptor_context)
        assert svc._task_context.kb_id == "custom_kb"


class TestRaptorServiceCollectDocInfo:
    """归类 `TestRaptorServiceCollectDocInfo` 相关的测试场景，便于集中阅读断言意图。"""

    def _make_mock_doc(self, name, type, parser_id, parser_config):
        """构造 `make 模拟 doc` 所需的测试数据或替身对象，便于复用场景搭建。"""
        mock_doc = MagicMock()
        mock_doc.name = name
        mock_doc.type = type
        mock_doc.parser_id = parser_id
        mock_doc.parser_config = parser_config
        return mock_doc

    def test_collect_doc_info_success(self):
        """验证 `测试 collect doc info success` 场景的行为与断言结果保持一致。"""
        doc_ids = ["doc_1", "doc_2"]

        mock_doc_1 = self._make_mock_doc(name="", type="pdf", parser_id="naive", parser_config={})
        mock_doc_2 = self._make_mock_doc(name="doc2.txt", type="txt", parser_id="manual", parser_config={"chunk_token_num": 512})

        def get_by_id_side_effect(doc_id):
            """执行 `get by id side effect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            if doc_id == "doc_1":
                return True, mock_doc_1
            if doc_id == "doc_2":
                return True, mock_doc_2
            return False, None

        with patch("rag.svr.task_executor_refactor.raptor_service.DocumentService") as mock_ds:
            mock_ds.get_by_id = MagicMock(side_effect=get_by_id_side_effect)
            result = RaptorService._collect_doc_info(doc_ids)

        assert len(result) == 2
        assert result["doc_1"]["name"] == ""
        assert result["doc_1"]["type"] == "pdf"
        assert result["doc_1"]["parser_id"] == "naive"
        assert result["doc_2"]["name"] == "doc2.txt"
        assert result["doc_2"]["type"] == "txt"
        assert result["doc_2"]["parser_id"] == "manual"
        assert result["doc_2"]["parser_config"] == {"chunk_token_num": 512}

    def test_collect_doc_info_empty_input(self):
        """验证 `测试 collect doc info empty 输入` 场景的行为与断言结果保持一致。"""
        result = RaptorService._collect_doc_info([])
        assert result == {}

    def test_collect_doc_info_deduplicates_doc_ids(self):
        """验证 `测试 collect doc info deduplicates doc ids` 场景的行为与断言结果保持一致。"""
        doc_ids = ["doc_1", "doc_1", "doc_2"]

        mock_doc = self._make_mock_doc(name="test.pdf", type="pdf", parser_id="naive", parser_config={})

        called_ids = []

        def get_by_id_side_effect(doc_id):
            """执行 `get by id side effect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            called_ids.append(doc_id)
            return True, mock_doc

        with patch("rag.svr.task_executor_refactor.raptor_service.DocumentService") as mock_ds:
            mock_ds.get_by_id = MagicMock(side_effect=get_by_id_side_effect)
            result = RaptorService._collect_doc_info(doc_ids)

        assert sorted(called_ids) == ["doc_1", "doc_2"]
        assert len(result) == 2

    def test_collect_doc_info_missing_document(self):
        """验证 `测试 collect doc info missing document` 场景的行为与断言结果保持一致。"""
        doc_ids = ["doc_1", "missing_doc"]

        mock_doc = self._make_mock_doc(name="test.pdf", type="pdf", parser_id="naive", parser_config={})

        def get_by_id_side_effect(doc_id):
            """执行 `get by id side effect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            if doc_id == "doc_1":
                return True, mock_doc
            return False, None

        with patch("rag.svr.task_executor_refactor.raptor_service.DocumentService") as mock_ds:
            mock_ds.get_by_id = MagicMock(side_effect=get_by_id_side_effect)
            result = RaptorService._collect_doc_info(doc_ids)

        assert len(result) == 1
        assert "doc_1" in result
        assert "missing_doc" not in result


class TestRaptorServiceScheduleRaptorCleanup:
    """归类 `TestRaptorServiceScheduleRaptorCleanup` 相关的测试场景，便于集中阅读断言意图。"""

    def test_schedule_cleanup_adds_entry(self):
        """验证 `测试 schedule 清理 adds entry` 场景的行为与断言结果保持一致。"""
        cleanup_list = []
        RaptorService._schedule_raptor_cleanup("doc_1", "tree_builder_a", cleanup_list)
        assert cleanup_list == [("doc_1", "tree_builder_a")]

    def test_schedule_cleanup_deduplicates(self):
        """验证 `测试 schedule 清理 deduplicates` 场景的行为与断言结果保持一致。"""
        cleanup_list = [("doc_1", "tree_builder_a")]
        RaptorService._schedule_raptor_cleanup("doc_1", "tree_builder_a", cleanup_list)
        assert len(cleanup_list) == 1

    def test_schedule_cleanup_keep_method_none(self):
        """验证 `测试 schedule 清理 保持 method none` 场景的行为与断言结果保持一致。"""
        cleanup_list = []
        RaptorService._schedule_raptor_cleanup("doc_1", None, cleanup_list)
        assert cleanup_list == [("doc_1", None)]

    def test_schedule_cleanup_multiple_docs(self):
        """验证 `测试 schedule 清理 multiple docs` 场景的行为与断言结果保持一致。"""
        cleanup_list = []
        RaptorService._schedule_raptor_cleanup("doc_1", "t1", cleanup_list)
        RaptorService._schedule_raptor_cleanup("doc_2", "t2", cleanup_list)
        RaptorService._schedule_raptor_cleanup("doc_3", None, cleanup_list)
        assert len(cleanup_list) == 3
        assert ("doc_1", "t1") in cleanup_list
        assert ("doc_2", "t2") in cleanup_list
        assert ("doc_3", None) in cleanup_list


# =============================================================================
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# =============================================================================


class TestRaptorServiceRunRaptorForKb:
    """归类 `TestRaptorServiceRunRaptorForKb` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.fixture
    def sample_chunks(self):
        """执行 `sample 分块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return [{"id": "chunk_1", "content_with_weight": "Summary 1"}]

    @pytest.fixture
    def raptor_config_file_scope(self):
        """执行 `raptor config 文件 scope` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {
            "raptor": {
                "tree_builder": "raptor",
                "clustering_method": "gmm",
                "scope": "file",
                "prompt": "summarize",
                "max_token": 512,
                "threshold": 0.5,
                "max_cluster": 64,
                "random_seed": 42,
            }
        }

    @pytest.fixture
    def raptor_config_dataset_scope(self):
        """执行 `raptor config dataset scope` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {
            "raptor": {
                "tree_builder": "raptor",
                "clustering_method": "gmm",
                "scope": "dataset",
                "prompt": "summarize",
                "max_token": 512,
                "threshold": 0.5,
                "max_cluster": 64,
                "random_seed": 42,
            }
        }

    # ---- Basic (文件-) ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_file_scope_delegates_to_file_level(self, mock_raptor_context, sample_chunks, raptor_config_file_scope):
        """验证 `测试 运行 raptor 用于 kb 文件 scope delegates 到 文件 level` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_1", "doc_2"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()
        vector_size = 128

        with (
            patch.object(
                svc,
                "_collect_doc_info",
                return_value={
                    "doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                    "doc_2": {"name": "b.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                },
            ),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
            patch.object(svc, "_run_dataset_level_raptor", new_callable=AsyncMock) as mock_dataset,
        ):
            mock_file.return_value = (sample_chunks, 42)
            chunks, tk_count, cleanup = await svc.run_raptor_for_kb(raptor_config_file_scope, chat_mdl, embd_mdl, vector_size, doc_ids)

        mock_file.assert_called_once()
        mock_dataset.assert_not_called()
        assert chunks == sample_chunks
        assert tk_count == 42

    # ---- Basic (-) ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_dataset_scope_delegates_to_dataset_level(self, mock_raptor_context, sample_chunks, raptor_config_dataset_scope):
        """验证 `测试 运行 raptor 用于 kb dataset scope delegates 到 dataset level` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_1"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()
        vector_size = 128

        with (
            patch.object(
                svc,
                "_collect_doc_info",
                return_value={
                    "doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                },
            ),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
            patch.object(svc, "_run_dataset_level_raptor", new_callable=AsyncMock) as mock_dataset,
        ):
            mock_dataset.return_value = (sample_chunks, 99)
            chunks, tk_count, cleanup = await svc.run_raptor_for_kb(raptor_config_dataset_scope, chat_mdl, embd_mdl, vector_size, doc_ids)

        mock_dataset.assert_called_once()
        mock_file.assert_not_called()
        assert chunks == sample_chunks
        assert tk_count == 99

    # ---- Empty / 没有 文档 ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_empty_doc_ids(self, mock_raptor_context, raptor_config_file_scope):
        """验证 `测试 运行 raptor 用于 kb empty doc ids` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()

        with (
            patch.object(svc, "_collect_doc_info", return_value={}),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
            patch.object(svc, "_run_dataset_level_raptor", new_callable=AsyncMock),
        ):
            mock_file.return_value = ([], 0)
            chunks, tk_count, cleanup = await svc.run_raptor_for_kb(raptor_config_file_scope, chat_mdl, embd_mdl, 128, [])

        assert chunks == []
        assert tk_count == 0
        assert cleanup == []

    # ---- 清理 通过 API ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_returns_cleanup_list(self, mock_raptor_context, raptor_config_file_scope):
        """验证 `测试 运行 raptor 用于 kb 返回 清理 列表` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_1"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()

        expected_cleanup = [("doc_1", "tree_builder_a")]

        with (
            patch.object(
                svc,
                "_collect_doc_info",
                return_value={
                    "doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                },
            ),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
        ):

            async def mock_run_file(*args, **kwargs):
                """提供 `模拟 运行 文件` 的测试替身逻辑，减少外部依赖干扰。"""
                cleanup_list = args[11]
                cleanup_list.append(("doc_1", "tree_builder_a"))
                return [{"id": "c1"}], 10

            mock_file.side_effect = mock_run_file
            chunks, tk_count, cleanup = await svc.run_raptor_for_kb(raptor_config_file_scope, chat_mdl, embd_mdl, 128, doc_ids)

        assert cleanup == expected_cleanup

    # ---- Dispatch ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_defaults_to_file_scope_when_no_raptor_key(self, mock_raptor_context):
        """验证 `测试 运行 raptor 用于 kb defaults 到 文件 scope when 没有 raptor key` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_1"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()
        config = {}  # No raptor key at 全部

        with (
            patch.object(
                svc,
                "_collect_doc_info",
                return_value={
                    "doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                },
            ),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
            patch.object(svc, "_run_dataset_level_raptor", new_callable=AsyncMock) as mock_dataset,
        ):
            mock_file.return_value = ([], 0)
            await svc.run_raptor_for_kb(config, chat_mdl, embd_mdl, 128, doc_ids)

        mock_file.assert_called_once()
        mock_dataset.assert_not_called()

    # ---- Vector ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_passes_vector_size_to_file_level(self, mock_raptor_context, sample_chunks, raptor_config_file_scope):
        """验证 `测试 运行 raptor 用于 kb passes vector size 到 文件 level` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_1"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()
        vector_size = 256

        with (
            patch.object(
                svc,
                "_collect_doc_info",
                return_value={
                    "doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}},
                },
            ),
            patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file,
        ):
            mock_file.return_value = (sample_chunks, 10)
            await svc.run_raptor_for_kb(raptor_config_file_scope, chat_mdl, embd_mdl, vector_size, doc_ids)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        # 中文学习注释：这里验证分页边界、全局位置或连续性约束是否正确。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        positional_args = mock_file.call_args[0]
        assert positional_args[5] == "q_256_vec"

    # ---- Document 收集阶段 通过 API ----

    @pytest.mark.asyncio
    async def test_run_raptor_for_kb_collects_doc_info(self, mock_raptor_context, raptor_config_file_scope):
        """验证 `测试 运行 raptor 用于 kb collects doc info` 场景的行为与断言结果保持一致。"""
        svc = RaptorService(mock_raptor_context)
        doc_ids = ["doc_a"]
        chat_mdl = MagicMock()
        embd_mdl = MagicMock()

        expected_info = {"doc_a": {"name": "file.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}}}

        with patch.object(svc, "_collect_doc_info", return_value=expected_info) as mock_collect, patch.object(svc, "_run_file_level_raptor", new_callable=AsyncMock) as mock_file:
            mock_file.return_value = ([], 0)
            await svc.run_raptor_for_kb(raptor_config_file_scope, chat_mdl, embd_mdl, 128, doc_ids)

        mock_collect.assert_called_once_with(doc_ids)
        # 验证 doc_info_by_id 作为 [7] 到 _run_file_level_raptor
        positional_args = mock_file.call_args[0]
        assert positional_args[7] == expected_info


class TestRaptorServiceFileLevelRaptorCheckpoint:
    """归类 `TestRaptorServiceFileLevelRaptorCheckpoint` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    async def test_file_level_raptor_existing_methods_exact_match_updates_progress(self):
        """验证 `测试 文件 level raptor existing methods exact match updates progress` 场景的行为与断言结果保持一致。"""
        ctx = make_task_context()
        svc = RaptorService(ctx)

        doc_ids = ["doc_1"]
        doc_info_by_id = {"doc_1": {"name": "a.pdf", "type": "pdf", "parser_id": "naive", "parser_config": {}}}
        raptor_config = {
            "scope": "file",
            "max_cluster": 64,
            "prompt": "test prompt",
            "max_token": 256,
            "threshold": 0.1,
            "random_seed": 0,
            "clustering_method": "gmm",
            "tree_builder": "raptor",
            "ext": {},
        }

        with patch.object(svc, "_get_raptor_chunk_methods", new_callable=AsyncMock) as mock_methods, patch.object(svc, "_should_skip_raptor", return_value=False):
            mock_methods.return_value = {"raptor"}

            result = await svc._run_file_level_raptor(
                raptor_config=raptor_config,
                tree_builder="raptor",
                clustering_method="gmm",
                chat_mdl=MagicMock(),
                embd_mdl=MagicMock(),
                vctr_nm="q_128_vec",
                doc_ids=doc_ids,
                doc_info_by_id=doc_info_by_id,
                max_errors=3,
                res=[],
                tk_count=0,
                cleanup_raptor_chunks=[],
            )

            msg_calls = [call.kwargs.get("msg", "") for call in ctx.progress_cb.call_args_list if call.kwargs.get("msg") is not None]
            assert any("already has" in m for m in msg_calls), f"Expected 'already has' progress message, got: {msg_calls}"

            prog_calls = [call.kwargs.get("prog") for call in ctx.progress_cb.call_args_list if call.kwargs.get("prog") is not None]
            assert len(prog_calls) > 0, "Expected progress_cb to be called with prog update"
            assert result[0] == []
