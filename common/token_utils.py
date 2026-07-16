#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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

"""
================================================================================
Token 统计工具（编码缓存、调用聚合、文本截断）
================================================================================

【这个文件是干什么的？】
  负责初始化 `tiktoken` 编码缓存、统计一次运行过程中的 token 使用量，
  并提供从响应中提取 token 数、按 token 截断字符串等能力。

【在项目中的角色】
  - 是 LLM 调用层的公共记账工具。
  - 不同组件发出的模型请求，最终都可以汇总到同一个 run 级 token 统计里。

【几个初学者需要知道的概念】
  - token 不是字符数；一个词、一个子词甚至一个符号都可能对应不同 token 数。
  - `ContextVar` 很适合挂载“当前这次运行的 token 统计桶”。
  - `cl100k_base` 是 OpenAI 常见模型使用的一套编码表。

【谁调用它？】
  - LLMBundle、Agent 运行流程、需要统计模型消耗或按 token 截断文本的模块。
================================================================================
"""

import contextvars
import hashlib
import logging
import os
import shutil
import threading

import tiktoken

from common.file_utils import get_project_base_directory


def _ensure_tiktoken_cache() -> str:
    """确保 `tiktoken` 本地缓存目录可用，并预热默认编码文件。"""
    cache_dir = get_project_base_directory()
    os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir

    bundled_encoding_path = get_project_base_directory("ragflow_deps", "cl100k_base.tiktoken")
    encoding_url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    cached_encoding_path = os.path.join(cache_dir, hashlib.sha1(encoding_url.encode()).hexdigest())

    if os.path.exists(bundled_encoding_path) and not os.path.exists(cached_encoding_path):
        shutil.copyfile(bundled_encoding_path, cached_encoding_path)

    return cache_dir


tiktoken_cache_dir = _ensure_tiktoken_cache()
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir
# 统一使用 cl100k_base 编码，避免不同调用点各自初始化。
encoder = tiktoken.get_encoding("cl100k_base")


# 每次 run 的 token 使用量汇总器。Canvas.run 会在每个 turn 开始时安装一个可变 dict，
# 后续所有 LLM 调用都把 usage 叠加到这里；默认 None 表示当前不在受跟踪的 run 内。
token_usage_sink: contextvars.ContextVar = contextvars.ContextVar("ragflow_token_usage_sink", default=None)

# 每次 run 的 Langfuse 关联属性，例如 {"session_id": ..., "user_id": ...}。
# 这样即使底层 LLMBundle 初始化时没有这些字段，也能把多个 generation 归并到同一会话。
langfuse_run_attrs: contextvars.ContextVar = contextvars.ContextVar("ragflow_langfuse_run_attrs", default=None)


# 并发调用时多个线程 / 协程可能共享同一个 sink dict，所以更新计数前要加锁。
_sink_lock = threading.Lock()


def record_run_token_usage(prompt_tokens: int = 0, completion_tokens: int = 0, total_tokens: int = 0) -> None:
    """
    把一次 LLM 调用的 token 使用量累计到当前 run 级统计桶中。

    如果当前没有安装 sink，则静默跳过。
    """
    sink = token_usage_sink.get()
    if sink is None:
        return
    try:
        with _sink_lock:
            sink["prompt_tokens"] += int(prompt_tokens or 0)
            sink["completion_tokens"] += int(completion_tokens or 0)
            sink["total_tokens"] += int(total_tokens or 0)
            sink["calls"] += 1
    except Exception:
        # 记账不能影响主流程，只在 debug 日志里保留线索。
        logging.debug("Failed to record run token usage", exc_info=True)


def usage_from_response(resp) -> dict:
    """
    从 LLM 响应对象中提取 `{prompt_tokens, completion_tokens, total_tokens}`。

    兼容对象风格和字典风格的 `usage` 结构；缺失字段时默认回退为 0。
    """
    out = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if resp is None:
        return out

    usage = None
    try:
        usage = getattr(resp, "usage", None)
        if usage is None and isinstance(resp, dict):
            usage = resp.get("usage")
    except Exception:
        usage = None
    if usage is None:
        return out

    def _get(obj, *names):
        for n in names:
            try:
                v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
            except Exception:
                v = None
            if v:
                return int(v)
        return 0

    out["prompt_tokens"] = _get(usage, "prompt_tokens", "input_tokens")
    out["completion_tokens"] = _get(usage, "completion_tokens", "output_tokens")
    out["total_tokens"] = _get(usage, "total_tokens")
    if not out["total_tokens"]:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


def num_tokens_from_string(string: str) -> int:
    """返回一段文本在当前编码器下对应的 token 数。"""
    try:
        code_list = encoder.encode(string)
        return len(code_list)
    except Exception:
        return 0


def total_token_count_from_response(resp):
    """
    从不同 provider 风格的响应结构中尽量提取总 token 数。

    这是一个宽松兜底函数；拿不到时返回 0。
    """
    if resp is None:
        return 0

    try:
        if hasattr(resp, "usage") and hasattr(resp.usage, "total_tokens"):
            return resp.usage.total_tokens
    except Exception:
        pass

    try:
        if hasattr(resp, "usage_metadata") and hasattr(resp.usage_metadata, "total_tokens"):
            return resp.usage_metadata.total_tokens
    except Exception:
        pass

    try:
        if hasattr(resp, "meta") and hasattr(resp.meta, "billed_units") and hasattr(resp.meta.billed_units, "input_tokens"):
            return resp.meta.billed_units.input_tokens
    except Exception:
        pass

    if isinstance(resp, dict) and "usage" in resp and "total_tokens" in resp["usage"]:
        try:
            return resp["usage"]["total_tokens"]
        except Exception:
            pass

    if isinstance(resp, dict) and "usage" in resp and "input_tokens" in resp["usage"] and "output_tokens" in resp["usage"]:
        try:
            return resp["usage"]["input_tokens"] + resp["usage"]["output_tokens"]
        except Exception:
            pass

    if isinstance(resp, dict) and "meta" in resp and "tokens" in resp["meta"] and "input_tokens" in resp["meta"]["tokens"] and "output_tokens" in resp["meta"]["tokens"]:
        try:
            return resp["meta"]["tokens"]["input_tokens"] + resp["meta"]["tokens"]["output_tokens"]
        except Exception:
            pass
    return 0


def truncate(string: str, max_len: int) -> str:
    """按 token 数截断文本，而不是按字符数硬截。"""
    return encoder.decode(encoder.encode(string)[:max_len])
