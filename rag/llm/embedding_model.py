"""
【这个文件是干什么的？】
封装多家向量模型的文本编码能力，并统一错误处理与批量调用。

=====
【在项目中的角色】
它位于检索召回链路的前端，是把文本转换成向量的核心适配层。

=====
【几个初学者需要知道的概念】
1. Embedding 模型输出向量，是向量检索的基础。
2. 批量编码可以减少请求次数，但要兼顾 token 限制。
3. 不同提供商的返回格式不同，因此需要统一解析。

=====
【谁调用它？】
索引构建、查询向量化、离线评测和任何需要把文本映射成向量的流程都会调用它。
"""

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
#
import json
import os
import threading
from abc import ABC
from contextlib import contextmanager
from urllib.parse import urljoin, urlparse
from json.decoder import JSONDecodeError

import dashscope
import numpy as np
import requests
from ollama import Client
from openai import OpenAI
from zhipuai import ZhipuAI

from common import settings
from common.exceptions import ModelException
from common.token_utils import num_tokens_from_string, truncate, total_token_count_from_response
from rag.llm.key_utils import _normalize_replicate_key
from rag.utils.url_utils import ensure_v1
import logging
import base64

logger = logging.getLogger(__name__)

# 常见 8K 上下文 embedding 模型的标准 token 上限（如 OpenAI
# `text-embedding-*`、Mistral、Bedrock Titan 等）。输入会先截断到这个
# 范围内，避免临界长度的 chunk 被 provider 拒绝。
DEFAULT_MAX_TOKENS = 8192


class EmbeddingError(ModelException):
    """
    做什么：
    - 对接 `EmbeddingError` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """


def _sorted_by_index(items):
    """
    做什么：
    - 执行 `_sorted_by_index` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `items`：参数 `items`，供当前函数内部逻辑使用。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    return sorted(items, key=lambda d: getattr(d, "index", 0))


def _raise_model_exception_if_failed(resp):
    """
    做什么：
    - 执行 `_raise_model_exception_if_failed` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `resp`：HTTP 或 SDK 返回对象。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    status_code = resp.status_code
    if status_code >= 400:
        if status_code < 500 and status_code not in [408, 429]:
            raise ModelException(f"status: {resp.status_code}, response: {resp.text}", retryable=False)
        raise ModelException(f"status: {resp.status_code}, response: {resp.text}", retryable=True)


def _dashscope_base_url_for_log(base_url: str) -> str:
    """
    做什么：
    - 执行 `_dashscope_base_url_for_log` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `base_url`：远端服务的基础地址。 类型提示为 `str`。

    返回：
    - 返回 `str` 类型结果，具体内容由实现逻辑决定。
    """
    return base_url.split("?", 1)[0].strip()[:256]


def _dashscope_native_http_api_url(base_url: str | None) -> str | None:
    """
    做什么：
    - 执行 `_dashscope_native_http_api_url` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `base_url`：远端服务的基础地址。 类型提示为 `str | None`。

    返回：
    - 返回 `str | None` 类型结果，具体内容由实现逻辑决定。
    """
    if not base_url:
        return None
    u = base_url.strip().rstrip("/")
    safe = _dashscope_base_url_for_log(u)
    if u.endswith("/api/v1"):
        logger.debug("DashScope Tongyi-Qianwen embedding: using native API base as configured (%s)", safe)
        return u
    # 这里按 URL 的主机名比较，而不是在整条 URL 字符串里做模糊匹配，
    # 这样像 `https://attacker.example/?u=dashscope-intl.aliyuncs.com` 这种
    # 地址就不会被误判。`urlparse()` 需要协议头；如果
    # 配置里的 `base_url` 只是裸主机名，就把整段字符串当作主机名处理。
    parsed = urlparse(u if "://" in u else "http://" + u)
    host = (parsed.hostname or "").lower()
    # 国际版（新加坡）DashScope 地址，适用于海外通义千问账户。
    if host == "dashscope-intl.aliyuncs.com" or host.endswith(".dashscope-intl.aliyuncs.com"):
        resolved = "https://dashscope-intl.aliyuncs.com/api/v1"
        logger.info(
            "DashScope Tongyi-Qianwen embedding: mapped configured base_url to intl native API (%s -> %s)",
            safe,
            resolved,
        )
        return resolved
    # 中国大陆默认 DashScope 主机。
    if host == "dashscope.aliyuncs.com" or host.endswith(".dashscope.aliyuncs.com"):
        resolved = "https://dashscope.aliyuncs.com/api/v1"
        logger.info(
            "DashScope Tongyi-Qianwen embedding: mapped configured base_url to CN native API (%s -> %s)",
            safe,
            resolved,
        )
        return resolved
    logger.warning(
        "DashScope Tongyi-Qianwen embedding: base_url is set but not recognized as a DashScope host; using SDK default endpoint (%s)",
        safe,
    )
    return None


@contextmanager
def _dashscope_native_api_url_scope(url: str | None):
    """
    做什么：
    - 执行 `_dashscope_native_api_url_scope` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `url`：参数 `url`，供当前函数内部逻辑使用。 类型提示为 `str | None`。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    if not url:
        yield
        return
    prev = getattr(dashscope, "base_http_api_url", None)
    dashscope.base_http_api_url = url
    try:
        yield
    finally:
        dashscope.base_http_api_url = prev


class Base(ABC):
    """
    做什么：
    - 定义当前文件下各具体实现共享的抽象接口或公共骨架。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        pass

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        raise NotImplementedError("Please implement encode method!")

    def encode_queries(self, text: str):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        raise NotImplementedError("Please implement encode method!")

    def _batched_encode(self, texts: list, call_fn, *, batch_size: int, truncate_to: int | None = None):
        """
        做什么：
        - 为 `Base` 适配器执行 `_batched_encode` 对应的具体模型交互逻辑。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。
        - `call_fn`：参数 `call_fn`，供当前函数内部逻辑使用。
        - `batch_size`：参数 `batch_size`，供当前函数内部逻辑使用。 类型提示为 `int`。
        - `truncate_to`：参数 `truncate_to`，供当前函数内部逻辑使用。 类型提示为 `int | None`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if truncate_to is not None:
            texts = [truncate(t, truncate_to) for t in texts]
        vectors = []
        token_count = 0
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                embeddings, tokens = call_fn(batch)
            except ModelException:
                # 这里已经是结构化的模型异常（而且可能可重试），直接继续向上抛。
                raise
            except Exception as e:
                logger.exception("%s embedding request failed", type(self).__name__)
                raise EmbeddingError(f"Embedding request failed for {type(self).__name__}. Error: {e}") from e
            vectors.extend(embeddings)
            token_count += tokens
        return np.array(vectors), token_count

    @staticmethod
    def _openai_http_embeddings(response):
        """
        做什么：
        - 为 `Base` 适配器执行 `_openai_http_embeddings` 对应的具体模型交互逻辑。

        关键参数：
        - `response`：HTTP 或 SDK 返回对象。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        _raise_model_exception_if_failed(response)
        res = response.json()
        if not isinstance(res, dict) or "data" not in res:
            raise ValueError(f"unexpected embeddings response (status {getattr(response, 'status_code', '?')}): {res}")
        # 保持结果顺序与输入一致：OpenAI 兼容返回里通常会带
        # 每项的 `index`，按它排序后在缺失场景下也只是稳定空操作。
        data = sorted(res["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data], total_token_count_from_response(res)


class BuiltinEmbed(Base):
    """
    做什么：
    - 对接 `BuiltinEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Builtin"
    MAX_TOKENS = {"Qwen/Qwen3-Embedding-0.6B": 30000, "BAAI/bge-m3": 8000, "BAAI/bge-small-en-v1.5": 500}
    _model = None
    _model_name = ""
    _max_tokens = 500
    _model_lock = threading.Lock()

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        logging.info(f"Initialize BuiltinEmbed according to settings.EMBEDDING_CFG: {settings.EMBEDDING_CFG}")
        embedding_cfg = settings.EMBEDDING_CFG
        if not BuiltinEmbed._model and "tei-" in os.getenv("COMPOSE_PROFILES", ""):
            with BuiltinEmbed._model_lock:
                BuiltinEmbed._model_name = settings.EMBEDDING_MDL
                BuiltinEmbed._max_tokens = BuiltinEmbed.MAX_TOKENS.get(settings.EMBEDDING_MDL, 500)
                BuiltinEmbed._model = HuggingFaceEmbed(embedding_cfg["api_key"], settings.EMBEDDING_MDL, base_url=embedding_cfg["base_url"])
        self._model = BuiltinEmbed._model
        self._model_name = BuiltinEmbed._model_name
        self._max_tokens = BuiltinEmbed._max_tokens

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        batch_size = 16
        # TEI is able to auto truncate inputs according to https://github.com/huggingface/text-embeddings-inference.
        token_count = 0
        batches = []
        for i in range(0, len(texts), batch_size):
            embeddings, token_count_delta = self._model.encode(texts[i : i + batch_size])
            token_count += token_count_delta
            batches.append(embeddings)
        ress = np.vstack(batches) if batches else np.array([])
        return ress, token_count

    def encode_queries(self, text: str):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._model.encode_queries(text)


class OpenAIEmbed(Base):
    """
    做什么：
    - 对接 `OpenAIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "OpenAI"

    def __init__(self, key, model_name="text-embedding-ada-002", base_url="https://api.openai.com/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.openai.com/v1"
        self.base_url = ensure_v1(base_url)
        self.client = OpenAI(api_key=key, base_url=self.base_url)
        self.model_name = model_name

    def _call(self, batch):
        """
        做什么：
        - 为 `OpenAIEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embeddings.create(input=batch, model=self.model_name, encoding_format="float", extra_body={"drop_params": True})
        return [d.embedding for d in _sorted_by_index(res.data)], total_token_count_from_response(res)

    def encode(self, texts: list):
        # OpenAI requires batch size <=16; 8191 is the documented per-input token ceiling.
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16, truncate_to=8191)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16, truncate_to=8191)
        return vectors[0], token_count


class LocalAIEmbed(Base):
    """
    做什么：
    - 对接 `LocalAIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "LocalAI"

    def __init__(self, key, model_name, base_url):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("Local embedding model url cannot be None")
        base_url = ensure_v1(base_url)
        self.client = OpenAI(api_key="empty", base_url=base_url)
        self.model_name = model_name.split("___")[0]

    def _call(self, batch):
        """
        做什么：
        - 为 `LocalAIEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embeddings.create(input=batch, model=self.model_name)
        # Local servers (LocalAI / LM Studio) usually omit usage data; fall back
        # to a local tiktoken count rather than fabricating a fixed number.
        tokens = total_token_count_from_response(res)
        if not tokens:
            tokens = sum(num_tokens_from_string(t) for t in batch)
        return [d.embedding for d in _sorted_by_index(res.data)], tokens

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16)
        return vectors[0], token_count


def _resolve_azure_credentials(key):
    """
    做什么：
    - 获取 `_resolve_azure_credentials` 相关的数据、配置或中间结果。

    关键参数：
    - `key`：模型密钥或认证配置。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    try:
        key_obj = json.loads(key)
        if isinstance(key_obj, dict):
            return key_obj.get("api_key", ""), key_obj.get("api_version", "2024-02-01")
        logging.warning("Azure credential payload parsed as JSON but is not an object; using raw api_key string")
    except (json.JSONDecodeError, TypeError):
        logging.warning("Azure credential payload is not valid JSON; using raw api_key string")
    return key, "2024-02-01"


class AzureEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `AzureEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Azure-OpenAI"

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        from openai.lib.azure import AzureOpenAI

        api_key, api_version = _resolve_azure_credentials(key)
        self.base_url = ensure_v1(kwargs["base_url"])
        self.client = AzureOpenAI(api_key=api_key, azure_endpoint=self.base_url, api_version=api_version)

        self.model_name = model_name


class AstraflowEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `AstraflowEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Astraflow"

    def __init__(self, key, model_name, base_url="https://api-us-ca.umodelverse.ai/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api-us-ca.umodelverse.ai/v1"
        super().__init__(key, model_name, base_url)


class AstraflowCNEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `AstraflowCNEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Astraflow-CN"

    def __init__(self, key, model_name, base_url="https://api.modelverse.cn/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.modelverse.cn/v1"
        super().__init__(key, model_name, base_url)


class FuturMixEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `FuturMixEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "FuturMix"

    def __init__(self, key, model_name="text-embedding-3-small", base_url="https://futurmix.ai/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://futurmix.ai/v1"
        super().__init__(key, model_name, base_url)
        logging.info("[FuturMix] Embedding initialized with model %s", model_name)


class BaiChuanEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `BaiChuanEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "BaiChuan"

    def __init__(self, key, model_name="Baichuan-Text-Embedding", base_url="https://api.baichuan-ai.com/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.baichuan-ai.com/v1"
        super().__init__(key, model_name, base_url)


class QWenEmbed(Base):
    """
    做什么：
    - 对接 `QWenEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """

    _FACTORY_NAME = "Tongyi-Qianwen"

    def __init__(self, key, model_name="text_embedding_v2", base_url=None, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.key = key
        self.model_name = model_name
        # Native API root for the SDK; None if base_url is absent or not a known DashScope host.
        self._dashscope_http_api_url = _dashscope_native_http_api_url(base_url)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        import time

        import dashscope

        batch_size = 4
        res = []
        token_count = 0
        texts = [truncate(t, 2048) for t in texts]
        for i in range(0, len(texts), batch_size):
            retry_max, retry_wait_secs = 5, 10
            for retry in range(retry_max):
                with _dashscope_native_api_url_scope(self._dashscope_http_api_url):
                    resp = dashscope.TextEmbedding.call(model=self.model_name, input=texts[i : i + batch_size], api_key=self.key, text_type="document")
                status_code = resp.status_code
                if status_code >= 400 and status_code < 500 and status_code not in [408, 429]:
                    # No need to retry for 4XX error
                    raise ModelException(f"Error, status: {status_code}, response: {resp}")
                if status_code == 200:
                    break
                if retry < retry_max - 1:
                    logging.warning(f"Got error response from DashScope API (status: {status_code}, response: {resp}). Wait {retry_wait_secs} seconds. Retrying...")
                    time.sleep(retry_wait_secs)
                else:
                    raise ModelException(f"Error after {retry_max} retries, status: {status_code}, response: {resp}")
            try:
                embds = [[] for _ in range(len(resp["output"]["embeddings"]))]
                for e in resp["output"]["embeddings"]:
                    embds[e["text_index"]] = e["embedding"]
                res.extend(embds)
                token_count += total_token_count_from_response(resp)
            except Exception as _e:
                logger.exception("QWenEmbed: failed to parse embedding response")
                raise EmbeddingError(f"Embedding request failed for QWenEmbed. Error: {_e}; response={resp}") from _e
        return np.array(res), token_count

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        with _dashscope_native_api_url_scope(self._dashscope_http_api_url):
            resp = dashscope.TextEmbedding.call(model=self.model_name, input=text[:2048], api_key=self.key, text_type="query")
        status_code = resp.status_code
        if status_code != 200:
            raise ModelException(f"Error: status: {status_code}: code: {resp.get('code')}, message: {resp.get('message')}")
            # No need to retry for 4XX error
        try:
            return np.array(resp["output"]["embeddings"][0]["embedding"]), total_token_count_from_response(resp)
        except Exception as _e:
            logger.exception("QWenEmbed: failed to parse query embedding response")
            raise EmbeddingError(f"Embedding request failed for QWenEmbed. Error: {_e}; response={resp}") from _e


class ZhipuEmbed(Base):
    """
    做什么：
    - 对接 `ZhipuEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "ZHIPU-AI"

    def __init__(self, key, model_name="embedding-2", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.client = ZhipuAI(api_key=key)
        self.model_name = model_name

    def _max_len(self):
        # Per-model input ceilings; fall back to the standard 8K limit for any
        # other model rather than leaving oversized inputs untruncated.
        """
        做什么：
        - 为 `ZhipuEmbed` 适配器执行 `_max_len` 对应的具体模型交互逻辑。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if self.model_name.lower() == "embedding-2":
            return 512
        if self.model_name.lower() == "embedding-3":
            return 3072
        return DEFAULT_MAX_TOKENS

    def _call(self, batch):
        # Batch like the other OpenAI-style providers: one request per batch
        # instead of one request per text. Sort by index so the batched results
        # stay aligned with input order.
        """
        做什么：
        - 为 `ZhipuEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embeddings.create(input=batch, model=self.model_name)
        return [d.embedding for d in _sorted_by_index(res.data)], total_token_count_from_response(res)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16, truncate_to=self._max_len())

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16, truncate_to=self._max_len())
        return vectors[0], token_count


class OllamaEmbed(Base):
    """
    做什么：
    - 对接 `OllamaEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Ollama"

    _special_tokens = ["<|endoftext|>"]

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.base_url = ensure_v1(kwargs["base_url"])
        self.client = Client(host=self.base_url) if not key or key == "x" else Client(host=self.base_url, headers={"Authorization": f"Bearer {key}"})
        self.model_name = model_name
        self.keep_alive = kwargs.get("ollama_keep_alive", int(os.environ.get("OLLAMA_KEEP_ALIVE", -1)))

    @classmethod
    def _strip_special(cls, text: str) -> str:
        """
        做什么：
        - 为 `OllamaEmbed` 适配器执行 `_strip_special` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回 `str` 类型结果，具体内容由实现逻辑决定。
        """
        for token in cls._special_tokens:
            text = text.replace(token, "")
        return text

    def _call(self, batch):
        # Batch via client.embed (accepts a list `input`) instead of one
        # client.embeddings request per text. `truncate=True` lets Ollama clip
        # oversized inputs to the model's real context length server-side, which
        # is more accurate than a client-side cl100k estimate.
        """
        做什么：
        - 为 `OllamaEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        cleaned = [self._strip_special(t) for t in batch]
        res = self.client.embed(model=self.model_name, input=cleaned, truncate=True, options={"use_mmap": True}, keep_alive=self.keep_alive)
        # Ollama reports real prompt token usage in `prompt_eval_count`; fall
        # back to a local count only if the server omits it (never a fixed 128).
        tokens = res.get("prompt_eval_count") or 0
        if not tokens:
            tokens = sum(num_tokens_from_string(t) for t in cleaned)
        return res["embeddings"], tokens

    def encode(self, texts: list):
        # No client-side truncation: Ollama truncates to the model context above.
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16)
        return vectors[0], token_count


class XinferenceEmbed(Base):
    """
    做什么：
    - 对接 `XinferenceEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Xinference"

    def __init__(self, key, model_name="", base_url=""):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        base_url = ensure_v1(base_url)
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model_name = model_name

    def _call(self, batch):
        """
        做什么：
        - 为 `XinferenceEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embeddings.create(input=batch, model=self.model_name)
        return [d.embedding for d in _sorted_by_index(res.data)], total_token_count_from_response(res)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16)
        return vectors[0], token_count


class YoudaoEmbed(Base):
    """
    做什么：
    - 对接 `YoudaoEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Youdao"
    _client = None

    def __init__(self, key=None, model_name="maidalun1020/bce-embedding-base_v1", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        pass

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        batch_size = 10
        res = []
        token_count = 0
        for t in texts:
            token_count += num_tokens_from_string(t)
        for i in range(0, len(texts), batch_size):
            embds = YoudaoEmbed._client.encode(texts[i : i + batch_size])
            res.extend(embds)
        return np.array(res), token_count

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        embds = YoudaoEmbed._client.encode([text])
        return np.array(embds[0]), num_tokens_from_string(text)


class JinaMultiVecEmbed(Base):
    """
    做什么：
    - 对接 `JinaMultiVecEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Jina"

    def __init__(self, key, model_name="jina-embeddings-v4", base_url="https://api.jina.ai/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.base_url = "https://api.jina.ai/v1/embeddings"
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        self.model_name = model_name

    @staticmethod
    def _as_input_item(text):
        """
        做什么：
        - 为 `JinaMultiVecEmbed` 适配器执行 `_as_input_item` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if isinstance(text, str):
            return {"text": text}
        # bytes -> base64 encoded image
        try:
            base64.b64decode(text, validate=True)
            return {"image": text.decode("utf8")}
        except Exception:
            return {"image": base64.b64encode(text).decode("utf8")}

    def encode(self, texts: list[str | bytes], task="retrieval.passage"):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list[str | bytes]`。
        - `task`：参数 `task`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        def _call(batch):
            """
            做什么：
            - 为 `JinaMultiVecEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

            关键参数：
            - `batch`：参数 `batch`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            data = {"model": self.model_name, "input": [self._as_input_item(t) for t in batch]}
            if "v4" in self.model_name:
                data["return_multivector"] = True
            if "v3" in self.model_name or "v4" in self.model_name:
                data["task"] = task
                data["truncate"] = True  # let Jina truncate oversized inputs server-side
            response = requests.post(self.base_url, headers=self.headers, json=data, timeout=30)
            _raise_model_exception_if_failed(response)
            res = response.json()
            embs = []
            for d in res["data"]:
                if data.get("return_multivector", False):  # v4
                    embs.append(np.asarray(d["embeddings"], dtype=np.float32).mean(axis=0))
                else:  # v2/v3
                    embs.append(np.asarray(d["embedding"], dtype=np.float32))
            return embs, total_token_count_from_response(res)

        # Inputs may be image bytes, so token truncation is left to the server.
        return self._batched_encode(texts, _call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self.encode([text], task="retrieval.query")
        return vectors[0], token_count


class MistralEmbed(Base):
    """
    做什么：
    - 对接 `MistralEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Mistral"

    def __init__(self, key, model_name="mistral-embed", base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        from mistralai.client import MistralClient

        self.client = MistralClient(api_key=key)
        self.model_name = model_name

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        import time
        import random

        texts = [truncate(t, DEFAULT_MAX_TOKENS) for t in texts]
        batch_size = 16
        ress = []
        token_count = 0
        for i in range(0, len(texts), batch_size):
            retry_max = 5
            while retry_max > 0:
                try:
                    res = self.client.embeddings(input=texts[i : i + batch_size], model=self.model_name)
                    ress.extend([d.embedding for d in res.data])
                    token_count += total_token_count_from_response(res)
                    break
                except Exception as _e:
                    if retry_max == 1:
                        logger.exception("MistralEmbed: embedding request failed after retries")
                        raise EmbeddingError(f"Embedding request failed for MistralEmbed. Error: {_e}") from _e
                    delay = random.uniform(20, 60)
                    time.sleep(delay)
                    retry_max -= 1
        return np.array(ress), token_count

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        import time
        import random

        retry_max = 5
        while retry_max > 0:
            try:
                res = self.client.embeddings(input=[truncate(text, DEFAULT_MAX_TOKENS)], model=self.model_name)
                return np.array(res.data[0].embedding), total_token_count_from_response(res)
            except Exception as _e:
                if retry_max == 1:
                    logger.exception("MistralEmbed: query embedding request failed after retries")
                    raise EmbeddingError(f"Embedding request failed for MistralEmbed. Error: {_e}") from _e
                delay = random.randint(20, 60)
                time.sleep(delay)
                retry_max -= 1


class BedrockEmbed(Base):
    """
    做什么：
    - 对接 `BedrockEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Bedrock"

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        import boto3

        # `key` protocol (backend stores as JSON string in `api_key`):
        # - Must decode into a dict.
        # - Required: `auth_mode`, `bedrock_region`.
        # - Supported auth modes:
        #   - "access_key_secret": requires `bedrock_ak` + `bedrock_sk`.
        #   - "iam_role": requires `aws_role_arn` and assumes role via STS.
        #   - else: treated as "assume_role" (default AWS credential chain).
        key = json.loads(key)
        mode = key.get("auth_mode")
        if not mode:
            logging.error("Bedrock auth_mode is not provided in the key")
            raise ValueError("Bedrock auth_mode must be provided in the key")

        self.bedrock_region = key.get("bedrock_region")

        self.model_name = model_name
        self.is_amazon = self.model_name.split(".")[0] == "amazon"
        self.is_cohere = self.model_name.split(".")[0] == "cohere"

        if mode == "access_key_secret":
            self.bedrock_ak = key.get("bedrock_ak")
            self.bedrock_sk = key.get("bedrock_sk")
            self.client = boto3.client(service_name="bedrock-runtime", region_name=self.bedrock_region, aws_access_key_id=self.bedrock_ak, aws_secret_access_key=self.bedrock_sk)
        elif mode == "iam_role":
            self.aws_role_arn = key.get("aws_role_arn")
            sts_client = boto3.client("sts", region_name=self.bedrock_region)
            resp = sts_client.assume_role(RoleArn=self.aws_role_arn, RoleSessionName="BedrockSession")
            creds = resp["Credentials"]

            self.client = boto3.client(
                service_name="bedrock-runtime",
                aws_access_key_id=creds["AccessKeyId"],
                aws_secret_access_key=creds["SecretAccessKey"],
                aws_session_token=creds["SessionToken"],
            )
        else:  # assume_role
            self.client = boto3.client("bedrock-runtime", region_name=self.bedrock_region)

    def _extract_vector(self, model_response):
        # Titan returns {"embedding": [...]}; Cohere returns {"embeddings": [[...]]}.
        """
        做什么：
        - 解析或提取 `_extract_vector` 相关信息。

        关键参数：
        - `model_response`：参数 `model_response`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if self.is_cohere:
            return model_response["embeddings"][0]
        return model_response["embedding"]

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        def _call(batch):
            # Titan accepts a single input per call, so batch_size is 1.
            """
            做什么：
            - 为 `BedrockEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

            关键参数：
            - `batch`：参数 `batch`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            text = batch[0]
            if self.is_amazon:
                body = {"inputText": text}
            elif self.is_cohere:
                body = {"texts": [text], "input_type": "search_document"}
            response = self.client.invoke_model(modelId=self.model_name, body=json.dumps(body))
            model_response = json.loads(response["body"].read())
            # Bedrock does not report token usage; count locally.
            return [self._extract_vector(model_response)], num_tokens_from_string(text)

        return self._batched_encode(texts, _call, batch_size=1, truncate_to=DEFAULT_MAX_TOKENS)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = truncate(text, DEFAULT_MAX_TOKENS)
        token_count = num_tokens_from_string(text)
        if self.is_amazon:
            body = {"inputText": text}
        elif self.is_cohere:
            body = {"texts": [text], "input_type": "search_query"}
        try:
            response = self.client.invoke_model(modelId=self.model_name, body=json.dumps(body))
            model_response = json.loads(response["body"].read())
            return np.array(self._extract_vector(model_response)), token_count
        except Exception as _e:
            logger.exception("BedrockEmbed: query embedding request failed")
            raise EmbeddingError(f"Embedding request failed for BedrockEmbed. Error: {_e}") from _e


class GeminiEmbed(Base):
    """
    做什么：
    - 对接 `GeminiEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Gemini"

    def __init__(self, key, model_name="gemini-embedding-001", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        from google import genai
        from google.genai import types

        self.key = key
        self.model_name = model_name[7:] if model_name.startswith("models/") else model_name
        self.client = genai.Client(api_key=self.key)
        self.types = types

    @staticmethod
    def _parse_embedding_vector(embedding):
        """
        做什么：
        - 解析或提取 `_parse_embedding_vector` 相关信息。

        关键参数：
        - `embedding`：参数 `embedding`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if isinstance(embedding, dict):
            values = embedding.get("values")
            if values is None:
                values = embedding.get("embedding")
            if values is not None:
                return values

        values = getattr(embedding, "values", None)
        if values is None:
            values = getattr(embedding, "embedding", None)
        if values is not None:
            return values

        raise TypeError(f"Unsupported embedding payload: {type(embedding)}")

    @classmethod
    def _parse_embedding_response(cls, response):
        """
        做什么：
        - 解析或提取 `_parse_embedding_response` 相关信息。

        关键参数：
        - `response`：HTTP 或 SDK 返回对象。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if response is None:
            raise ValueError("Embedding response is empty")

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, dict):
            embeddings = response.get("embeddings")

        if embeddings is None:
            return [cls._parse_embedding_vector(response)]

        return [cls._parse_embedding_vector(item) for item in embeddings]

    def _build_embedding_config(self):
        """
        做什么：
        - 构造 `_build_embedding_config` 对应的结果结构。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        task_type = "RETRIEVAL_DOCUMENT"
        if hasattr(self.types, "TaskType"):
            task_type = getattr(self.types.TaskType, "RETRIEVAL_DOCUMENT", task_type)
        try:
            return self.types.EmbedContentConfig(task_type=task_type, title="Embedding of single string")
        except TypeError:
            # Compatible with SDK versions that do not accept title in embed config.
            return self.types.EmbedContentConfig(task_type=task_type)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        config = self._build_embedding_config()

        def _call(batch):
            """
            做什么：
            - 为 `GeminiEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

            关键参数：
            - `batch`：参数 `batch`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            result = self.client.models.embed_content(model=self.model_name, contents=batch, config=config)
            # Gemini embeddings do not report token usage; count locally.
            return self._parse_embedding_response(result), sum(num_tokens_from_string(t) for t in batch)

        return self._batched_encode(texts, _call, batch_size=16, truncate_to=2048)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        config = self._build_embedding_config()
        token_count = num_tokens_from_string(text)
        try:
            result = self.client.models.embed_content(
                model=self.model_name,
                contents=[truncate(text, 2048)],
                config=config,
            )
            return np.array(self._parse_embedding_response(result)[0]), token_count
        except Exception as _e:
            logger.exception("GeminiEmbed: query embedding request failed")
            raise EmbeddingError(f"Embedding request failed for GeminiEmbed. Error: {_e}") from _e


class NvidiaEmbed(Base):
    """
    做什么：
    - 对接 `NvidiaEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "NVIDIA"

    def __init__(self, key, model_name, base_url="https://integrate.api.nvidia.com/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://integrate.api.nvidia.com/v1/embeddings"
        self.api_key = key
        self.base_url = ensure_v1(base_url)
        self.headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
            "authorization": f"Bearer {self.api_key}",
        }
        self.model_name = model_name
        if model_name == "nvidia/embed-qa-4":
            self.base_url = "https://ai.api.nvidia.com/v1/retrieval/nvidia/embeddings"
            self.model_name = "NV-Embed-QA"
        if model_name == "snowflake/arctic-embed-l":
            self.base_url = "https://ai.api.nvidia.com/v1/retrieval/snowflake/arctic-embed-l/embeddings"

    def _call(self, batch, input_type="query"):
        """
        做什么：
        - 为 `NvidiaEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。
        - `input_type`：参数 `input_type`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        payload = {
            "input": batch,
            "input_type": input_type,
            "model": self.model_name,
            "encoding_format": "float",
            "truncate": "END",  # NVIDIA truncates oversized inputs server-side.
        }
        response = requests.post(self.base_url, headers=self.headers, json=payload, timeout=30)
        return self._openai_http_embeddings(response)

    def encode(self, texts: list):
        # NVIDIA NIM expects "passage" for documents (indexing) and "query" for retrieval.
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, lambda b: self._call(b, "passage"), batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], lambda b: self._call(b, "query"), batch_size=16)
        return vectors[0], token_count


class LmStudioEmbed(LocalAIEmbed):
    """
    做什么：
    - 对接 `LmStudioEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "LM-Studio"

    def __init__(self, key, model_name, base_url):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("Local llm url cannot be None")
        base_url = ensure_v1(base_url)
        self.client = OpenAI(api_key="lm-studio", base_url=base_url)
        self.model_name = model_name


class OpenAI_APIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `OpenAI_APIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = ["VLLM", "OpenAI-API-Compatible"]

    def __init__(self, key, model_name, base_url):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("url cannot be None")
        base_url = ensure_v1(base_url)
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model_name = model_name.split("___")[0]


class CoHereEmbed(Base):
    """
    做什么：
    - 对接 `CoHereEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Cohere"

    def __init__(self, key, model_name, base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        from cohere import Client

        self.client = Client(api_key=key)
        self.model_name = model_name

    def _call(self, batch):
        """
        做什么：
        - 为 `CoHereEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embed(
            texts=batch,
            model=self.model_name,
            input_type="search_document",
            embedding_types=["float"],
            truncate="END",  # let Cohere clip oversized inputs server-side instead of hard-failing
        )
        return list(res.embeddings.float), total_token_count_from_response(res)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        try:
            res = self.client.embed(
                texts=[text],
                model=self.model_name,
                input_type="search_query",
                embedding_types=["float"],
                truncate="END",
            )
            return np.array(res.embeddings.float[0]), int(total_token_count_from_response(res))
        except Exception as _e:
            logger.exception("CoHereEmbed: query embedding request failed")
            raise EmbeddingError(f"Embedding request failed for CoHereEmbed. Error: {_e}") from _e


class TogetherAIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `TogetherAIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "TogetherAI"

    def __init__(self, key, model_name, base_url="https://api.together.xyz/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.together.xyz/v1"
        super().__init__(key, model_name, base_url=base_url)


class PerfXCloudEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `PerfXCloudEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "PerfXCloud"

    def __init__(self, key, model_name, base_url="https://cloud.perfxlab.cn/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://cloud.perfxlab.cn/v1"
        super().__init__(key, model_name, base_url)


class UpstageEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `UpstageEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Upstage"

    def __init__(self, key, model_name, base_url="https://api.upstage.ai/v1/solar"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.upstage.ai/v1/solar"
        super().__init__(key, model_name, base_url)


class SILICONFLOWEmbed(Base):
    """
    做什么：
    - 对接 `SILICONFLOWEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "SILICONFLOW"

    def __init__(self, key, model_name, base_url="https://api.siliconflow.cn/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        normalized_base_url = (base_url or "").strip()
        if not normalized_base_url:
            normalized_base_url = "https://api.siliconflow.cn/v1/embeddings"
        if "/embeddings" not in normalized_base_url:
            normalized_base_url = urljoin(f"{normalized_base_url.rstrip('/')}/", "embeddings").rstrip("/")
        self.headers = {
            "accept": "application/json",
            "content-type": "application/json",
            "authorization": f"Bearer {key}",
        }
        self.base_url = normalized_base_url
        self.model_name = model_name

    def _clean_batch(self, batch):
        """
        做什么：
        - 为 `SILICONFLOWEmbed` 适配器执行 `_clean_batch` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if self.model_name in ["BAAI/bge-large-zh-v1.5", "BAAI/bge-large-en-v1.5"]:
            # limit 512, 340 is almost safe
            return [" " if not text.strip() else truncate(text, 256) for text in batch]
        return [" " if not text.strip() else text for text in batch]

    def _call(self, batch):
        """
        做什么：
        - 为 `SILICONFLOWEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        payload = {
            "model": self.model_name,
            "input": self._clean_batch(batch),
            "encoding_format": "float",
        }
        response = requests.post(self.base_url, json=payload, headers=self.headers, timeout=30)
        return self._openai_http_embeddings(response)

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        vectors, token_count = self._batched_encode([text], self._call, batch_size=16)
        return vectors[0], token_count


class ReplicateEmbed(Base):
    """
    做什么：
    - 对接 `ReplicateEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Replicate"

    def __init__(self, key, model_name, base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        from replicate.client import Client

        self.model_name = model_name
        self.client = Client(api_token=_normalize_replicate_key(key))

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        batch_size = 16
        token_count = sum([num_tokens_from_string(text) for text in texts])
        ress = []
        for i in range(0, len(texts), batch_size):
            res = self.client.run(self.model_name, input={"texts": texts[i : i + batch_size]})
            ress.extend(res)
        return np.array(ress), token_count

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embed(self.model_name, input={"texts": [text]})
        return np.array(res), num_tokens_from_string(text)


class BaiduYiyanEmbed(Base):
    """
    做什么：
    - 对接 `BaiduYiyanEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "BaiduYiyan"

    def __init__(self, key, model_name, base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        import qianfan

        key = json.loads(key)
        ak = key.get("yiyan_ak", "")
        sk = key.get("yiyan_sk", "")
        self.client = qianfan.Embedding(ak=ak, sk=sk)
        self.model_name = model_name

    def encode(self, texts: list, batch_size=16):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。
        - `batch_size`：参数 `batch_size`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        try:
            res = self.client.do(model=self.model_name, texts=texts).body
            return (
                np.array([r["embedding"] for r in res["data"]]),
                total_token_count_from_response(res),
            )
        except Exception as _e:
            logger.exception("BaiduYiyanEmbed: embedding request failed")
            raise EmbeddingError(f"Embedding request failed for BaiduYiyanEmbed. Error: {_e}") from _e

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        try:
            res = self.client.do(model=self.model_name, texts=[text]).body
            return (
                np.array([r["embedding"] for r in res["data"]]),
                total_token_count_from_response(res),
            )
        except Exception as _e:
            logger.exception("BaiduYiyanEmbed: query embedding request failed")
            raise EmbeddingError(f"Embedding request failed for BaiduYiyanEmbed. Error: {_e}") from _e


class VoyageEmbed(Base):
    """
    做什么：
    - 对接 `VoyageEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Voyage AI"

    def __init__(self, key, model_name, base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        import voyageai

        self.client = voyageai.Client(api_key=key)
        self.model_name = model_name

    def _call(self, batch):
        """
        做什么：
        - 为 `VoyageEmbed` 适配器执行 `_call` 对应的具体模型交互逻辑。

        关键参数：
        - `batch`：参数 `batch`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        res = self.client.embed(texts=batch, model=self.model_name, input_type="document")
        # `_batched_encode` accumulates these per-batch vectors and returns a
        # single np.ndarray, so encode() keeps the np.ndarray contract.
        return res.embeddings, res.total_tokens

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._batched_encode(texts, self._call, batch_size=16)

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        try:
            res = self.client.embed(texts=text, model=self.model_name, input_type="query")
            return np.array(res.embeddings)[0], res.total_tokens
        except Exception as _e:
            logger.exception("VoyageEmbed: query embedding request failed")
            raise EmbeddingError(f"Embedding request failed for VoyageEmbed. Error: {_e}") from _e


class HuggingFaceEmbed(Base):
    """
    做什么：
    - 对接 `HuggingFaceEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "HuggingFace"

    def __init__(self, key, model_name, base_url=None, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not model_name:
            raise ValueError("Model name cannot be None")
        self.key = key
        self.model_name = model_name.split("___")[0]
        self.base_url = base_url or "http://127.0.0.1:8080"

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        response = requests.post(f"{self.base_url}/embed", json={"inputs": texts}, headers={"Content-Type": "application/json"}, timeout=30)
        _raise_model_exception_if_failed(response)
        # TEI auto-truncates oversized inputs, so no client-side truncation is needed.
        return np.array(response.json()), sum([num_tokens_from_string(text) for text in texts])

    def encode_queries(self, text: str):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        response = requests.post(f"{self.base_url}/embed", json={"inputs": text}, headers={"Content-Type": "application/json"}, timeout=30)
        _raise_model_exception_if_failed(response)
        return np.array(response.json()[0]), num_tokens_from_string(text)


class VolcEngineEmbed(Base):
    """
    做什么：
    - 对接 `VolcEngineEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "VolcEngine"

    def __init__(self, key, model_name, base_url="https://ark.cn-beijing.volces.com/api/v3"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://ark.cn-beijing.volces.com/api/v3"
        self.base_url = base_url

        try:
            cfg = json.loads(key)
            self.ark_api_key = cfg.get("ark_api_key", "")
        except JSONDecodeError:
            self.ark_api_key = key
        self.model_name = model_name

    @staticmethod
    def _extract_embedding(result: dict) -> list[float]:
        """
        做什么：
        - 解析或提取 `_extract_embedding` 相关信息。

        关键参数：
        - `result`：参数 `result`，供当前函数内部逻辑使用。 类型提示为 `dict`。

        返回：
        - 返回 `list[float]` 类型结果，具体内容由实现逻辑决定。
        """
        if not isinstance(result, dict):
            raise TypeError(f"Unexpected response type: {type(result)}")

        data = result.get("data")
        if data is None:
            raise KeyError("Missing 'data' in response")

        if isinstance(data, list):
            if not data:
                raise ValueError("Empty 'data' in response")
            item = data[0]
        elif isinstance(data, dict):
            item = data
        else:
            raise TypeError(f"Unexpected 'data' type: {type(data)}")

        if not isinstance(item, dict):
            raise TypeError("Unexpected item shape in 'data'")
        if "embedding" not in item:
            raise KeyError("Missing 'embedding' in response item")
        return item["embedding"]

    def _encode_texts(self, texts: list[str]):
        """
        做什么：
        - 为 `VolcEngineEmbed` 适配器执行 `_encode_texts` 对应的具体模型交互逻辑。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list[str]`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        from common.http_client import sync_request

        url = f"{self.base_url}/embeddings/multimodal"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.ark_api_key}"}

        ress: list[list[float]] = []
        total_tokens = 0
        for text in texts:
            request_body = {"model": self.model_name, "input": [{"type": "text", "text": text}]}
            response = sync_request(method="POST", url=url, headers=headers, json=request_body, timeout=60)
            if response.status_code != 200:
                raise EmbeddingError(f"Embedding request failed for VolcEngineEmbed. Error: {response.status_code} - {response.text}")
            result = response.json()
            try:
                ress.append(self._extract_embedding(result))
                total_tokens += total_token_count_from_response(result)
            except Exception as _e:
                logger.exception("VolcEngineEmbed: failed to parse embedding response")
                raise EmbeddingError(f"Embedding request failed for VolcEngineEmbed. Error: {_e}; response={result}") from _e

        return np.array(ress), total_tokens

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return self._encode_texts(texts)

    def encode_queries(self, text: str):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        embeddings, tokens = self._encode_texts([text])
        return embeddings[0], tokens


class GPUStackEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `GPUStackEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "GPUStack"

    def __init__(self, key, model_name, base_url):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("url cannot be None")
        base_url = ensure_v1(base_url)

        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model_name = model_name


class NovitaEmbed(SILICONFLOWEmbed):
    """
    做什么：
    - 对接 `NovitaEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "NovitaAI"

    def __init__(self, key, model_name, base_url="https://api.novita.ai/v3/openai/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.novita.ai/v3/openai/embeddings"
        super().__init__(key, model_name, base_url)


class GiteeEmbed(SILICONFLOWEmbed):
    """
    做什么：
    - 对接 `GiteeEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "GiteeAI"

    def __init__(self, key, model_name, base_url="https://ai.gitee.com/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://ai.gitee.com/v1/embeddings"
        super().__init__(key, model_name, base_url)


class DeepInfraEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `DeepInfraEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "DeepInfra"

    def __init__(self, key, model_name, base_url="https://api.deepinfra.com/v1/openai"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.deepinfra.com/v1/openai"
        super().__init__(key, model_name, base_url)


class Ai302Embed(Base):
    """
    做什么：
    - 对接 `Ai302Embed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "302.AI"

    def __init__(self, key, model_name, base_url="https://api.302.ai/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.302.ai/v1/embeddings"
        super().__init__(key, model_name, base_url)


class CometAPIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `CometAPIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "CometAPI"

    def __init__(self, key, model_name, base_url="https://api.cometapi.com/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.cometapi.com/v1"
        super().__init__(key, model_name, base_url)


class DeerAPIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `DeerAPIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "DeerAPI"

    def __init__(self, key, model_name, base_url="https://api.deerapi.com/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.deerapi.com/v1"
        super().__init__(key, model_name, base_url)


class JiekouAIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `JiekouAIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Jiekou.AI"

    def __init__(self, key, model_name, base_url="https://api.jiekou.ai/openai/v1/embeddings"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.jiekou.ai/openai/v1/embeddings"
        super().__init__(key, model_name, base_url)


class RAGconEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `RAGconEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """

    _FACTORY_NAME = "RAGcon"

    def __init__(self, key, model_name="text-embedding-3-small", base_url=None):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://connect.ragcon.com/v1"

        super().__init__(key, model_name, base_url)


class PerplexityEmbed(Base):
    """
    做什么：
    - 对接 `PerplexityEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Perplexity"

    def __init__(self, key, model_name="pplx-embed-v1-0.6b", base_url="https://api.perplexity.ai"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.perplexity.ai"
        self.base_url = base_url.rstrip("/")
        self.api_key = key
        self.model_name = model_name
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    @staticmethod
    def _decode_base64_int8(b64_str):
        """
        做什么：
        - 为 `PerplexityEmbed` 适配器执行 `_decode_base64_int8` 对应的具体模型交互逻辑。

        关键参数：
        - `b64_str`：参数 `b64_str`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        raw = base64.b64decode(b64_str)
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)

    def _is_contextualized(self):
        """
        做什么：
        - 判断 `_is_contextualized` 对应的条件是否成立。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return "context" in self.model_name

    def encode(self, texts: list):
        """
        做什么：
        - 把输入内容编码成模型可用的向量表示。

        关键参数：
        - `texts`：待批量处理的文本列表。 类型提示为 `list`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        batch_size = 512
        ress = []
        token_count = 0

        if self._is_contextualized():
            url = f"{self.base_url}/v1/contextualizedembeddings"
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                payload = {
                    "model": self.model_name,
                    "input": [[chunk] for chunk in batch],
                    "encoding_format": "base64_int8",
                }
                response = requests.post(url, headers=self.headers, json=payload, timeout=30)
                _raise_model_exception_if_failed(response)
                try:
                    res = response.json()
                    for doc in res["data"]:
                        for chunk_emb in doc["data"]:
                            ress.append(self._decode_base64_int8(chunk_emb["embedding"]))
                    token_count += res.get("usage", {}).get("total_tokens", 0)
                except Exception as _e:
                    logger.exception("PerplexityEmbed: failed to parse contextualized embedding response")
                    raise EmbeddingError(f"Embedding request failed for PerplexityEmbed. Error: {response.text}") from _e
        else:
            url = f"{self.base_url}/v1/embeddings"
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                payload = {
                    "model": self.model_name,
                    "input": batch,
                    "encoding_format": "base64_int8",
                }
                response = requests.post(url, headers=self.headers, json=payload, timeout=30)
                _raise_model_exception_if_failed(response)
                try:
                    res = response.json()
                    for d in res["data"]:
                        ress.append(self._decode_base64_int8(d["embedding"]))
                    token_count += res.get("usage", {}).get("total_tokens", 0)
                except Exception as _e:
                    logger.exception("PerplexityEmbed: failed to parse embedding response")
                    raise EmbeddingError(f"Embedding request failed for PerplexityEmbed. Error: {response.text}") from _e

        return np.array(ress), token_count

    def encode_queries(self, text):
        """
        做什么：
        - 把查询文本编码成检索阶段可直接使用的向量。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        embds, cnt = self.encode([text])
        return np.array(embds[0]), cnt


class NewAPIEmbed(OpenAIEmbed):
    """
    做什么：
    - 对接 `NewAPIEmbed` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "New API"

    def __init__(self, key, model_name, base_url):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("url cannot be None")
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model_name = model_name.split("___")[0]
