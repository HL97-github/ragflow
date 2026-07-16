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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_task_context.py` 的单元测试，围绕 `task 上下文` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import MagicMock
from rag.svr.task_executor_refactor.task_context import TaskContext, TaskLimiters, TaskCallbacks


def _make_ctx(task, **kwargs):
    """构造 `make ctx` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return TaskContext(
        task=task,
        limiters=kwargs.get("limiters", TaskLimiters()),
        callbacks=kwargs.get("callbacks", TaskCallbacks()),
        write_interceptor=kwargs.get("write_interceptor", None),
    )


class TestTaskContextInit:
    """归类 `TestTaskContextInit` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_with_minimal_task(self):
        """验证 `测试 init with 最小化的 task` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.id == "task_1"

    def test_init_with_all_parameters(self):
        """验证 `测试 init with 全部 parameters` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        chat_limiter = MagicMock()
        minio_limiter = MagicMock()
        chunk_limiter = MagicMock()
        embed_limiter = MagicMock()
        kg_limiter = MagicMock()
        write_interceptor = MagicMock()
        progress_callback = MagicMock()
        has_canceled_func = MagicMock()

        ctx = TaskContext(
            task=task,
            limiters=TaskLimiters(
                chat=chat_limiter,
                minio=minio_limiter,
                chunk=chunk_limiter,
                embed=embed_limiter,
                kg=kg_limiter,
            ),
            callbacks=TaskCallbacks(
                progress=progress_callback,
                has_canceled=has_canceled_func,
            ),
            write_interceptor=write_interceptor,
        )

        assert ctx.chat_limiter is chat_limiter
        assert ctx.minio_limiter is minio_limiter
        assert ctx.chunk_limiter is chunk_limiter
        assert ctx.embed_limiter is embed_limiter
        assert ctx.kg_limiter is kg_limiter
        assert ctx.write_interceptor is write_interceptor
        assert ctx.callbacks.progress is progress_callback
        assert ctx.has_canceled_func is has_canceled_func

    def test_init_defaults_for_callbacks(self):
        """验证 `测试 init defaults 用于 callbacks` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        ctx.callbacks.progress()
        assert ctx.has_canceled_func("task_1") is False


class TestTaskContextIdentityProperties:
    """归类 `TestTaskContextIdentityProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_id(self):
        """验证 `测试 id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_123", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.id == "task_123"

    def test_tenant_id(self):
        """验证 `测试 tenant id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.tenant_id == "tenant_1"

    def test_kb_id_default(self):
        """验证 `测试 kb id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.kb_id == ""

    def test_kb_id(self):
        """验证 `测试 kb id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "kb_id": "kb_1"}
        ctx = _make_ctx(task=task)
        assert ctx.kb_id == "kb_1"

    def test_doc_id_default(self):
        """验证 `测试 doc id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.doc_id == ""

    def test_doc_id(self):
        """验证 `测试 doc id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "doc_id": "doc_1"}
        ctx = _make_ctx(task=task)
        assert ctx.doc_id == "doc_1"

    def test_doc_ids_default(self):
        """验证 `测试 doc ids 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.doc_ids == []

    def test_doc_ids(self):
        """验证 `测试 doc ids` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "doc_ids": ["doc_1", "doc_2"]}
        ctx = _make_ctx(task=task)
        assert ctx.doc_ids == ["doc_1", "doc_2"]


class TestTaskContextDocumentMetadataProperties:
    """归类 `TestTaskContextDocumentMetadataProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_name_default(self):
        """验证 `测试 name 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.name == ""

    def test_name(self):
        """验证 `测试 name` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "name": "test.pdf"}
        ctx = _make_ctx(task=task)
        assert ctx.name == "test.pdf"

    def test_location_default(self):
        """验证 `测试 location 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.location == ""

    def test_size_default(self):
        """验证 `测试 size 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.size == 0

    def test_size(self):
        """验证 `测试 size` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "size": 1024}
        ctx = _make_ctx(task=task)
        assert ctx.size == 1024


class TestTaskContextParserProperties:
    """归类 `TestTaskContextParserProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_parser_id_default(self):
        """验证 `测试 parser id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.parser_id == ""

    def test_parser_id(self):
        """验证 `测试 parser id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "parser_id": "naive"}
        ctx = _make_ctx(task=task)
        assert ctx.parser_id == "naive"

    def test_parser_config_default(self):
        """验证 `测试 parser config 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.parser_config == {}

    def test_parser_config(self):
        """验证 `测试 parser config` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "parser_config": {"chunk_size": 512}}
        ctx = _make_ctx(task=task)
        assert ctx.parser_config == {"chunk_size": 512}

    def test_kb_parser_config_default(self):
        """验证 `测试 kb parser config 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.kb_parser_config == {}

    def test_kb_parser_config(self):
        """验证 `测试 kb parser config` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "kb_parser_config": {"language": "en"}}
        ctx = _make_ctx(task=task)
        assert ctx.kb_parser_config == {"language": "en"}


class TestTaskContextLanguageAndModelProperties:
    """归类 `TestTaskContextLanguageAndModelProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_language_default(self):
        """验证 `测试 language 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.language == "Chinese"

    def test_language(self):
        """验证 `测试 language` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "language": "zh"}
        ctx = _make_ctx(task=task)
        assert ctx.language == "zh"

    def test_llm_id_default(self):
        """验证 `测试 llm id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.llm_id == ""

    def test_llm_id(self):
        """验证 `测试 llm id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "llm_id": "gpt-4"}
        ctx = _make_ctx(task=task)
        assert ctx.llm_id == "gpt-4"

    def test_embd_id_default(self):
        """验证 `测试 embd id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.embd_id == ""

    def test_embd_id(self):
        """验证 `测试 embd id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "embd_id": "text-embedding-ada-002"}
        ctx = _make_ctx(task=task)
        assert ctx.embd_id == "text-embedding-ada-002"


class TestTaskContextPageRangeProperties:
    """归类 `TestTaskContextPageRangeProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_from_page_default(self):
        """验证 `测试 从 页 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.from_page == 0

    def test_from_page(self):
        """验证 `测试 从 页` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "from_page": 10}
        ctx = _make_ctx(task=task)
        assert ctx.from_page == 10

    def test_to_page_default(self):
        """验证 `测试 到 页 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.to_page == -1

    def test_to_page(self):
        """验证 `测试 到 页` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "to_page": 100}
        ctx = _make_ctx(task=task)
        assert ctx.to_page == 100


class TestTaskContextTaskTypeAndRoutingProperties:
    """归类 `TestTaskContextTaskTypeAndRoutingProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_task_type_default(self):
        """验证 `测试 task 类型 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.task_type == ""

    def test_task_type(self):
        """验证 `测试 task 类型` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "task_type": "raptor"}
        ctx = _make_ctx(task=task)
        assert ctx.task_type == "raptor"

    def test_dataflow_id_default(self):
        """验证 `测试 dataflow id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.dataflow_id == ""

    def test_dataflow_id(self):
        """验证 `测试 dataflow id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "dataflow_id": "flow_1"}
        ctx = _make_ctx(task=task)
        assert ctx.dataflow_id == "flow_1"


class TestTaskContextAdditionalProperties:
    """归类 `TestTaskContextAdditionalProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_pagerank_default(self):
        """验证 `测试 pagerank 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.pagerank == 0

    def test_pagerank(self):
        """验证 `测试 pagerank` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "pagerank": 10}
        ctx = _make_ctx(task=task)
        assert ctx.pagerank == 10

    def test_file_default(self):
        """验证 `测试 文件 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.file is None

    def test_file(self):
        """验证 `测试 文件` 场景的行为与断言结果保持一致。"""
        file_obj = MagicMock()
        task = {"id": "task_1", "tenant_id": "tenant_1", "file": file_obj}
        ctx = _make_ctx(task=task)
        assert ctx.file is file_obj


class TestTaskContextMemoryProperties:
    """归类 `TestTaskContextMemoryProperties` 相关的测试场景，便于集中阅读断言意图。"""

    def test_memory_id_default(self):
        """验证 `测试 memory id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.memory_id == ""

    def test_memory_id(self):
        """验证 `测试 memory id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "memory_id": "mem_1"}
        ctx = _make_ctx(task=task)
        assert ctx.memory_id == "mem_1"

    def test_source_id_default(self):
        """验证 `测试 source id 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.source_id == ""

    def test_source_id(self):
        """验证 `测试 source id` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "source_id": "src_1"}
        ctx = _make_ctx(task=task)
        assert ctx.source_id == "src_1"

    def test_message_dict_default(self):
        """验证 `测试 message dict 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.message_dict == {}

    def test_message_dict(self):
        """验证 `测试 message dict` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "message_dict": {"key": "value"}}
        ctx = _make_ctx(task=task)
        assert ctx.message_dict == {"key": "value"}


class TestTaskContextRawTask:
    """归类 `TestTaskContextRawTask` 相关的测试场景，便于集中阅读断言意图。"""

    def test_raw_task_returns_original_dict(self):
        """验证 `测试 raw task 返回 原始 dict` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "custom_key": "value"}
        ctx = _make_ctx(task=task)
        assert ctx.raw_task is task

    def test_get_existing_key(self):
        """验证 `测试 get existing key` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1", "custom_key": "value"}
        ctx = _make_ctx(task=task)
        assert ctx.get("custom_key") == "value"

    def test_get_nonexistent_key_returns_none(self):
        """验证 `测试 get nonexistent key 返回 none` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.get("missing") is None

    def test_get_with_default(self):
        """验证 `测试 get with 默认` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        assert ctx.get("missing", "default") == "default"


class TestTaskContextProgressCallback:
    """归类 `TestTaskContextProgressCallback` 相关的测试场景，便于集中阅读断言意图。"""

    def test_progress_cb_is_set_in_init(self):
        """验证 `测试 progress cb 是 set 在 init` 场景的行为与断言结果保持一致。"""
        task = {"id": "task_1", "tenant_id": "tenant_1"}
        ctx = _make_ctx(task=task)
        # _progress_cb 在 __init__
        assert hasattr(ctx, "_progress_cb")
        assert ctx._progress_cb is not None
