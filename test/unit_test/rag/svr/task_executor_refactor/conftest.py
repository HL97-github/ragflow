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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/conftest.py` 的单元测试，围绕 `conftest` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================
# 中文学习注释：这里交代默认测试配置、夹具工厂或模拟对象的用途。
# 依赖 错误 在 测试 收集阶段 This 允许 测试 到 运行 不依赖
# 要求 TensorFlow 到 be 安装
import sys
from unittest.mock import MagicMock

# 创建 parametric_umap 的模拟模块，满足 的导入检查
_mock_parametric_umap = MagicMock()
sys.modules.setdefault("umap.parametric_umap", _mock_parametric_umap)
sys.modules.setdefault("umap", MagicMock())

import asyncio
import uuid
from typing import Any, Dict, List
from unittest.mock import MagicMock, AsyncMock, patch

import numpy as np
import pytest

from rag.svr.task_executor_refactor.task_context import TaskContext, TaskLimiters, TaskCallbacks
from rag.svr.task_executor_refactor.recording_context import (
    RecordingContext,
    set_recording_context,
)


# =============================================================================
# 异步 限流器 夹具
# =============================================================================


class AsyncMockLimiter:
    """提供 `AsyncMockLimiter` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    async def __aenter__(self):
        """异步实现 `__aenter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    async def __aexit__(self, *args):
        """异步实现 `__aexit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        pass


@pytest.fixture
def mock_limiter():
    """提供 `模拟 限流器` 的测试替身逻辑，减少外部依赖干扰。"""
    return asyncio.Semaphore(5)


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


@pytest.fixture
def standard_task_dict() -> Dict[str, Any]:
    """返回 `标准 task dict` 的默认测试配置，便于聚焦核心断言。"""
    return {
        "id": f"task_{uuid.uuid4().hex[:8]}",
        "tenant_id": "tenant_test",
        "kb_id": "kb_test",
        "doc_id": "doc_test",
        "name": "test_document.pdf",
        "location": "/path/to/test_document.pdf",
        "size": 1024,
        "parser_id": "naive",
        "parser_config": {
            "auto_keywords": 0,
            "auto_questions": 0,
            "enable_metadata": False,
        },
        "kb_parser_config": {},
        "language": "en",
        "llm_id": "llm_test",
        "embd_id": "embd_test",
        "from_page": 0,
        "to_page": -1,
        "task_type": "standard",
        "pagerank": 0,
    }


@pytest.fixture
def dataflow_task_dict() -> Dict[str, Any]:
    """执行 `dataflow task dict` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    task = standard_task_dict()
    task["task_type"] = "dataflow"
    task["dataflow_id"] = "dataflow_test"
    return task


@pytest.fixture
def raptor_task_dict() -> Dict[str, Any]:
    """执行 `raptor task dict` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    task = standard_task_dict()
    task["task_type"] = "raptor"
    task["doc_ids"] = ["doc_1", "doc_2"]
    return task


@pytest.fixture
def graphrag_task_dict() -> Dict[str, Any]:
    """执行 `graphrag task dict` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    task = standard_task_dict()
    task["task_type"] = "graphrag"
    task["doc_ids"] = ["doc_1"]
    return task


@pytest.fixture
def memory_task_dict() -> Dict[str, Any]:
    """执行 `memory task dict` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {
        "id": f"task_{uuid.uuid4().hex[:8]}",
        "task_type": "memory",
        "memory_id": "mem_test",
        "source_id": "src_test",
        "message_dict": {"role": "user", "content": "test"},
    }


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


@pytest.fixture
def task_context(standard_task_dict, mock_limiter, recording_context):
    """执行 `task 上下文` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    ctx = TaskContext(
        task=standard_task_dict,
        limiters=TaskLimiters(
            chat=mock_limiter,
            minio=mock_limiter,
            chunk=mock_limiter,
            embed=mock_limiter,
            kg=mock_limiter,
        ),
        callbacks=TaskCallbacks(
            progress=MagicMock(),
            has_canceled=MagicMock(return_value=False),
        ),
        recording_context=recording_context,
    )
    return ctx


@pytest.fixture
def canceled_task_context(standard_task_dict, mock_limiter, recording_context):
    """执行 `已取消 task 上下文` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    ctx = TaskContext(
        task=standard_task_dict,
        limiters=TaskLimiters(
            chat=mock_limiter,
            minio=mock_limiter,
            chunk=mock_limiter,
            embed=mock_limiter,
            kg=mock_limiter,
        ),
        callbacks=TaskCallbacks(
            progress=MagicMock(),
            has_canceled=MagicMock(return_value=True),
        ),
        recording_context=recording_context,
    )
    return ctx


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


@pytest.fixture(autouse=True)
def recording_context():
    """执行 `记录 上下文` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    ctx = RecordingContext()
    set_recording_context(ctx)
    yield ctx
    # 清理说明： 重置 全局 上下文 之后 测试
    set_recording_context(RecordingContext())


@pytest.fixture(autouse=True)
def cleanup_resources(request):
    """执行 `清理 resources` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    yield
    import warnings

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        try:
            policy = asyncio.get_event_loop_policy()
            loop = policy.get_event_loop()
            if not loop.is_closed():
                loop.close()
        except RuntimeError:
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            pass


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


class MockEmbeddingModel:
    """提供 `MockEmbeddingModel` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, vector_size: int = 128):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.vector_size = vector_size
        self.max_length = 512
        self.llm_name = "mock_embedding"

    def encode(self, texts: List[str]):
        """执行 `encode` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        vectors = np.random.rand(len(texts), self.vector_size).astype(np.float32)
        token_count = sum(len(t.split()) for t in texts)
        return vectors, token_count

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    def __exit__(self, *args):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        pass


class MockChatModel:
    """提供 `MockChatModel` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.llm_name = "mock_chat"
        self.max_length = 4096

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    def __exit__(self, *args):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        pass

    async def async_chat(self, system_prompt, messages, **kwargs):
        """异步执行 `异步 聊天` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return '{"key": "value"}'


@pytest.fixture
def mock_embedding_model():
    """提供 `模拟 Embedding model` 的测试替身逻辑，减少外部依赖干扰。"""
    return MockEmbeddingModel(vector_size=128)


@pytest.fixture
def mock_chat_model():
    """提供 `模拟 聊天 model` 的测试替身逻辑，减少外部依赖干扰。"""
    return MockChatModel()


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


def create_patch_embedding_model(vectors=None, vector_size=128):
    """构造 `创建 补丁 Embedding model` 所需的测试数据或替身对象，便于复用场景搭建。"""
    if vectors is None:
        vectors = np.random.rand(1, vector_size).astype(np.float32)

    mock_model = MagicMock()
    mock_model.encode.return_value = (vectors, 10)
    mock_model.max_length = 512
    mock_model.llm_name = "mock_embedding"
    mock_model.__enter__ = MagicMock(return_value=mock_model)
    mock_model.__exit__ = MagicMock(return_value=False)

    return (
        patch(
            "rag.svr.task_executor_refactor.task_handler.resolve_model_config",
            return_value=MagicMock(),
        ),
        patch(
            "rag.svr.task_executor_refactor.task_handler.LLMBundle",
            return_value=mock_model,
        ),
        patch(
            "rag.svr.task_executor_refactor.task_handler.get_tenant_default_model_by_type",
            return_value=MagicMock(),
        ),
    )


def create_patch_docstore_insert():
    """构造 `创建 补丁 docstore insert` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return patch(
        "common.settings.docStoreConn",
        new_callable=MagicMock,
    )


def create_patch_storage_binary(binary_data=b"fake pdf content"):
    """构造 `创建 补丁 存储 binary` 所需的测试数据或替身对象，便于复用场景搭建。"""
    mock_async = AsyncMock(return_value=binary_data)
    return patch(
        "rag.svr.task_executor_refactor.task_handler.File2DocumentService.get_storage_address",
        return_value=("bucket_test", "name_test"),
    ), patch(
        "rag.svr.task_executor_refactor.task_handler.thread_pool_exec",
        new_callable=MagicMock,
        return_value=mock_async,
    )


def create_patch_parser_chunking(chunks=None):
    """构造 `创建 补丁 parser chunking` 所需的测试数据或替身对象，便于复用场景搭建。"""
    if chunks is None:
        chunks = [
            {
                "content_with_weight": "This is a test chunk content.",
                "page_num_int": [0],
                "top_int": [0],
                "position_int": [0, 0, 0, 0],
            }
        ]

    mock_async = AsyncMock(return_value=chunks)
    return patch(
        "rag.svr.task_executor_refactor.chunk_service.thread_pool_exec",
        new_callable=MagicMock,
        return_value=mock_async,
    )


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


def create_mock_embedding_model(vector_size: int = 128):
    """构造 `创建 模拟 Embedding model` 所需的测试数据或替身对象，便于复用场景搭建。"""
    mock_model = MagicMock()

    def mock_encode(texts):
        """提供 `模拟 encode` 的测试替身逻辑，减少外部依赖干扰。"""
        n = len(texts) if isinstance(texts, list) else 1
        return (
            np.random.rand(n, vector_size).astype(np.float32),
            10 * n,
        )

    mock_model.encode = mock_encode
    mock_model.max_length = 512
    mock_model.llm_name = "mock_embedding"
    mock_model.__enter__ = MagicMock(return_value=mock_model)
    mock_model.__exit__ = MagicMock(return_value=False)
    return mock_model


def create_mock_chat_model():
    """构造 `创建 模拟 聊天 model` 所需的测试数据或替身对象，便于复用场景搭建。"""
    mock_model = MagicMock()
    mock_model.llm_name = "mock_chat"
    mock_model.__enter__ = MagicMock(return_value=mock_model)
    mock_model.__exit__ = MagicMock(return_value=False)
    return mock_model


def create_mock_settings():
    """构造 `创建 模拟 settings` 所需的测试数据或替身对象，便于复用场景搭建。"""
    mock_settings = MagicMock()
    mock_settings.STORAGE_IMPL = MagicMock()
    mock_settings.STORAGE_IMPL.get = MagicMock(return_value=b"fake binary content")
    mock_settings.docStoreConn = MagicMock()
    mock_settings.docStoreConn.create_idx = MagicMock(return_value=None)
    mock_settings.docStoreConn.insert = MagicMock(return_value=None)
    mock_settings.docStoreConn.delete = MagicMock(return_value=None)
    mock_settings.docStoreConn.index_exist = MagicMock(return_value=True)
    mock_settings.docStoreConn.search = MagicMock(return_value={"hits": []})
    mock_settings.DOC_MAXIMUM_SIZE = 100 * 1024 * 1024  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    mock_settings.DOC_BULK_SIZE = 100
    mock_settings.retriever = MagicMock()
    return mock_settings


def create_default_chunks(count: int = 2) -> List[Dict[str, Any]]:
    """构造 `创建 默认 分块` 所需的测试数据或替身对象，便于复用场景搭建。"""
    chunks = []
    for i in range(count):
        chunks.append(
            {
                "id": f"chunk_{i}_{uuid.uuid4().hex[:6]}",
                "content_with_weight": f"This is test chunk content number {i}.",
                "page_num_int": [i],
                "top_int": [i * 100],
                "position_int": [i, 0, i + 1, 0],
                "doc_id": "doc_test",
                "kb_id": "kb_test",
                "docnm_kwd": "test_document.pdf",
            }
        )
    return chunks


def create_mock_chunk_service(chunks=None):
    """构造 `创建 模拟 分块 服务` 所需的测试数据或替身对象，便于复用场景搭建。"""
    if chunks is None:
        chunks = create_default_chunks(count=3)
    mock_service = MagicMock()
    mock_service.build_chunks = AsyncMock(return_value=chunks)
    mock_service.insert_chunks = AsyncMock(return_value=True)
    return mock_service


@pytest.fixture
def mock_embedding_model_factory():
    """提供 `模拟 Embedding model factory` 的测试替身逻辑，减少外部依赖干扰。"""
    return create_mock_embedding_model


@pytest.fixture
def mock_chat_model_factory():
    """提供 `模拟 聊天 model factory` 的测试替身逻辑，减少外部依赖干扰。"""
    return create_mock_chat_model


@pytest.fixture
def mock_settings_factory():
    """提供 `模拟 settings factory` 的测试替身逻辑，减少外部依赖干扰。"""
    return create_mock_settings


@pytest.fixture
def mock_chunk_service_factory():
    """提供 `模拟 分块 服务 factory` 的测试替身逻辑，减少外部依赖干扰。"""
    return create_mock_chunk_service


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


def make_task_context(**overrides):
    """构造 `make task 上下文` 所需的测试数据或替身对象，便于复用场景搭建。"""
    defaults = {
        "id": "task_1",
        "tenant_id": "tenant_1",
        "kb_id": "kb_1",
        "doc_id": "doc_1",
        "name": "test.pdf",
        "location": "/path/to/test.pdf",
        "language": "en",
        "parser_id": "naive",
        "parser_config": {},
        "kb_parser_config": {},
        "llm_id": "llm_1",
        "embd_id": "embd_1",
        "from_page": 0,
        "to_page": -1,
        "size": 1000,
        "pagerank": 0,
        "task_type": "standard",
        "dataflow_id": "",
        "doc_ids": [],
        "file": None,
        "memory_id": "",
        "source_id": "",
        "message_dict": {},
    }
    ctx = MagicMock()
    for k, v in defaults.items():
        setattr(ctx, k, v if k not in overrides else overrides.pop(k))

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    ctx.progress_cb = MagicMock()
    ctx.has_canceled_func = MagicMock(return_value=False)
    ctx.recording_context = MagicMock()
    ctx.write_interceptor = None

    # 原始任务字典 — 从 上下文
    ctx.raw_task = MagicMock()

    # 限流器 — 全部 使用 AsyncMockLimiter 从而 该 工作
    limiter = AsyncMockLimiter()
    ctx.chunk_limiter = limiter
    ctx.chat_limiter = limiter
    ctx.embed_limiter = limiter
    ctx.kg_limiter = limiter
    ctx.minio_limiter = limiter

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    for k, v in overrides.items():
        setattr(ctx, k, v)

    return ctx


# =============================================================================
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# =============================================================================


def create_mock_raptor_context():
    """构造 `创建 模拟 raptor 上下文` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return make_task_context()


@pytest.fixture
def mock_raptor_context():
    """提供 `模拟 raptor 上下文` 的测试替身逻辑，减少外部依赖干扰。"""
    return make_task_context()


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


class patch_embedding_binding:
    """封装 `补丁 Embedding 绑定` 相关补丁逻辑，便于在测试中复用。"""

    def __init__(self, vector_size: int = 128):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._vector_size = vector_size
        self._patches = []

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        mock_model = MagicMock()
        mock_model.encode = MagicMock(
            return_value=(
                np.random.rand(1, self._vector_size).astype(np.float32),
                10,
            )
        )
        mock_model.max_length = 512
        mock_model.llm_name = "mock_embedding"
        mock_model.__enter__ = MagicMock(return_value=mock_model)
        mock_model.__exit__ = MagicMock(return_value=False)

        self._patches = [
            patch(
                "rag.svr.task_executor_refactor.task_handler.resolve_model_config",
                return_value=MagicMock(),
            ),
            patch(
                "rag.svr.task_executor_refactor.task_handler.LLMBundle",
                return_value=mock_model,
            ),
            patch(
                "rag.svr.task_executor_refactor.task_handler.get_tenant_default_model_by_type",
                return_value=MagicMock(),
            ),
        ]
        for p in self._patches:
            p.__enter__()
        return self

    def __exit__(self, *args):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        for p in reversed(self._patches):
            p.__exit__(*args)


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


async def mock_thread_return_binary(func, *args, **kwargs):
    """提供 `模拟 thread 返回 binary` 的测试替身逻辑，减少外部依赖干扰。"""
    return b"fake pdf binary"


async def mock_thread_return_none(func, *args, **kwargs):
    """提供 `模拟 thread 返回 none` 的测试替身逻辑，减少外部依赖干扰。"""
    return None


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


def patch_get_storage_binary():
    """封装 `补丁 get 存储 binary` 相关补丁过程，方便测试时按需启用。"""
    return patch("rag.svr.task_executor_refactor.task_handler.TaskHandler._get_storage_binary", new_callable=AsyncMock, return_value=b"fake pdf binary")


def patch_task_handler_settings(mock_settings):
    """封装 `补丁 task handler settings` 相关补丁过程，方便测试时按需启用。"""
    return patch("rag.svr.task_executor_refactor.task_handler.settings", mock_settings)


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


def make_task_dict(**overrides):
    """构造 `make task dict` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return {
        "id": f"task_{uuid.uuid4().hex[:8]}",
        "tenant_id": "tenant_test",
        "kb_id": "kb_test",
        "doc_id": "doc_test",
        "name": "test_document.pdf",
        "location": "/path/to/test_document.pdf",
        "size": 1024,
        "parser_id": "naive",
        "parser_config": {"auto_keywords": 0, "auto_questions": 0, "enable_metadata": False},
        "kb_parser_config": {},
        "language": "en",
        "llm_id": "llm_test",
        "embd_id": "embd_test",
        "from_page": 0,
        "to_page": -1,
        "task_type": "standard",
        "pagerank": 0,
        **overrides,
    }


# =============================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# =============================================================================


class patch_pipeline_mocks:
    """封装 `补丁 pipeline 模拟对象` 相关补丁逻辑，便于在测试中复用。"""

    _MODULES = {
        "task_handler": "rag.svr.task_executor_refactor.task_handler",
        "chunk_service": "rag.svr.task_executor_refactor.chunk_service",
    }

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    _COMMON = [
        ("task_handler", "resolve_model_config", False),
        ("task_handler", "LLMBundle", False),
        ("task_handler", "get_tenant_default_model_by_type", False),
        ("task_handler", "search.index_name", False),
        ("task_handler", "thread_pool_exec", False),
        ("task_handler", "DocumentService", False),
    ]

    _STANDARD = [
        ("task_handler", "File2DocumentService", False),
        ("chunk_service", "thread_pool_exec", False),
        ("task_handler", "ChunkService", False),
    ]

    _RAPTOR = [
        ("task_handler", "KnowledgebaseService", False),
        ("task_handler", "RaptorService", False),
        ("task_handler", "ChunkService", False),
    ]

    _GRAPH_RAG = [
        ("task_handler", "KnowledgebaseService", False),
        ("task_handler", "run_graphrag_for_kb", True),
    ]

    def __init__(self, mode: str = "standard"):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._mode = mode
        self._stack = None

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        import contextlib
        from unittest.mock import patch, MagicMock, AsyncMock

        prefixes = list(self._COMMON)
        if self._mode == "standard":
            prefixes += self._STANDARD
        elif self._mode == "raptor":
            prefixes += self._RAPTOR
        elif self._mode == "graphrag":
            prefixes += self._GRAPH_RAG

        mocks = MagicMock()
        ctx_managers = []
        for mod_key, attr, use_async in prefixes:
            target = f"{self._MODULES[mod_key]}.{attr}"
            if use_async:
                cm = patch(target, new_callable=AsyncMock)
            else:
                cm = patch(target)

            mock_handle = cm.__enter__()
            setattr(mocks, attr.replace(".", "_"), mock_handle)
            ctx_managers.append(cm)

        self._stack = contextlib.ExitStack()
        self._ctx_managers = ctx_managers
        return mocks

    def __exit__(self, *args):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        for cm in reversed(self._ctx_managers):
            cm.__exit__(*args)
