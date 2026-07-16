#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#
"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `tts_cache` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`_ttl_seconds`、`_model_id`、`_build_key`、`_to_hex_string`、`synthesize_with_cache`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import binascii
import hashlib
import logging
import os
from typing import Any, Optional

from rag.utils.redis_conn import REDIS_CONN

_DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60
_KEY_PREFIX = "tts:cache:"


def _ttl_seconds() -> int:
    """
    概述：
        执行`_ttl_seconds`相关逻辑。
    
    参数：
    - 无显式参数。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    raw = os.environ.get("RAGFLOW_TTS_CACHE_TTL_SECONDS")
    if not raw:
        return _DEFAULT_TTL_SECONDS
    try:
        v = int(raw)
        return v if v > 0 else 0
    except ValueError:
        logging.warning("Invalid RAGFLOW_TTS_CACHE_TTL_SECONDS=%r, using default", raw)
        return _DEFAULT_TTL_SECONDS


def _model_id(tts_mdl: Any) -> Optional[str]:
    """
    概述：
        执行`_model_id`相关逻辑。
    
    参数：
    - `tts_mdl`：参数 `tts_mdl`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    cfg = getattr(tts_mdl, "model_config", None)
    if isinstance(cfg, dict):
        mid = cfg.get("id")
        if mid is not None:
            return str(mid)
        name = cfg.get("llm_name") or cfg.get("model_name")
        if name:
            return str(name)
    return None


def _build_key(tts_mdl: Any, text: str) -> Optional[str]:
    """
    概述：
        执行`_build_key`相关逻辑。
    
    参数：
    - `tts_mdl`：参数 `tts_mdl`，含义以当前调用链约定为准。
    - `text`：参数 `text`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    mid = _model_id(tts_mdl)
    if not mid:
        return None
    digest = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
    return f"{_KEY_PREFIX}{mid}:{digest}"


def _to_hex_string(value: Any) -> Optional[str]:
    """
    概述：
        执行`_to_hex_string`相关逻辑。
    
    参数：
    - `value`：参数 `value`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except Exception:
            return None
    if isinstance(value, str):
        return value
    return None


def synthesize_with_cache(tts_mdl: Any, cleaned_text: str) -> Optional[str]:
    """
    概述：
        执行`synthesize_with_cache`相关逻辑。
    
    参数：
    - `tts_mdl`：参数 `tts_mdl`，含义以当前调用链约定为准。
    - `cleaned_text`：参数 `cleaned_text`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not tts_mdl or not cleaned_text:
        return None

    key = _build_key(tts_mdl, cleaned_text)

    if key:
        try:
            cached = REDIS_CONN.get(key)
        except Exception as e:
            logging.warning("TTS cache lookup failed: %s", e)
            cached = None
        hex_cached = _to_hex_string(cached)
        if hex_cached:
            return hex_cached

    buf = b""
    try:
        for chunk in tts_mdl.tts(cleaned_text):
            if isinstance(chunk, (bytes, bytearray)):
                buf += bytes(chunk)
    except Exception as e:
        logging.error("TTS failed: %s (text length=%d)", e, len(cleaned_text))
        return None

    if not buf:
        return None

    hex_value = binascii.hexlify(buf).decode("utf-8")

    ttl = _ttl_seconds()
    if key and ttl > 0:
        try:
            REDIS_CONN.set(key, hex_value, exp=ttl)
        except Exception as e:
            logging.warning("TTS cache store failed: %s", e)

    return hex_value
