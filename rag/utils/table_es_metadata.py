#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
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
  说明 `table_es_metadata` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`_knowledgebase_service_cls`、`merge_table_parser_config_from_kb`、`table_parser_strip_doc_metadata_keys`、`_field_map_typed_key_for_column`、`_probe_es_typed_key_for_column`、`_resolve_es_chunk_field_key`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging

from common import settings
from common.metadata_utils import dedupe_list


def _knowledgebase_service_cls():
    """
    概述：
        执行`_knowledgebase_service_cls`相关逻辑。
    
    参数：
    - 无显式参数。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    from api.db.services.knowledgebase_service import KnowledgebaseService

    return KnowledgebaseService


def merge_table_parser_config_from_kb(task: dict) -> dict:
    """
    概述：
        合并`merge_table_parser_config_from_kb`相关逻辑。
    
    参数：
    - `task`：任务字典或任务上下文。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    pc = task.get("parser_config") or {}
    if task.get("parser_id", "").lower() != "table" or not task.get("kb_parser_config"):
        return pc
    out = dict(pc)
    kb_pc = task["kb_parser_config"]
    for _k in ("table_column_mode", "table_column_roles", "table_column_names"):
        if _k in kb_pc:
            out[_k] = kb_pc[_k]
    return out


def table_parser_strip_doc_metadata_keys(eff_parser_config: dict) -> frozenset[str]:
    """
    概述：
        执行`table_parser_strip_doc_metadata_keys`相关逻辑。
    
    参数：
    - `eff_parser_config`：`eff_parser_config` 对应的配置对象。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    names = eff_parser_config.get("table_column_names")
    if names:
        return frozenset(str(n).strip() for n in names if n is not None and str(n).strip())
    roles = eff_parser_config.get("table_column_roles") or {}
    return frozenset(str(k).strip() for k in roles if k is not None and str(k).strip())


def _field_map_typed_key_for_column(field_map: dict, col: str) -> str | None:
    """
    概述：
        执行`_field_map_typed_key_for_column`相关逻辑。
    
    参数：
    - `field_map`：参数 `field_map`，含义以当前调用链约定为准。
    - `col`：参数 `col`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not field_map or not col:
        return None
    col_s = str(col).strip()
    col_norm = col_s.replace("_", " ").strip().lower()
    for tk, disp in field_map.items():
        disp_s = str(disp).strip()
        if disp_s.lower() == col_norm or disp_s.lower() == col_s.lower():
            return tk
    return None


def _probe_es_typed_key_for_column(col: str, sample_chunk: dict) -> str | None:
    """
    概述：
        执行`_probe_es_typed_key_for_column`相关逻辑。
    
    参数：
    - `col`：参数 `col`，含义以当前调用链约定为准。
    - `sample_chunk`：参数 `sample_chunk`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not col or not isinstance(sample_chunk, dict):
        return None
    base_raw = str(col).strip()
    if not base_raw:
        return None
    base_norm = base_raw.replace("_", " ").strip().lower().replace(" ", "")
    suffixes = ("_tks", "_raw", "_dt", "_long", "_flt", "_kwd")
    for key in sample_chunk.keys():
        key_s = str(key)
        if not key_s:
            continue
        key_norm = key_s.strip().lower()
        if key_norm == base_raw.lower() or key_norm.replace("_", "").replace(" ", "") == base_norm:
            return key_s
    for key in sample_chunk.keys():
        key_s = str(key)
        if not key_s:
            continue
        key_lower = key_s.lower()
        for sfx in suffixes:
            if key_lower.endswith(sfx):
                core = key_lower[: -len(sfx)]
                core_norm = core.replace("_", "").replace(" ", "")
                if core_norm == base_norm:
                    return key_s
    return None


def _resolve_es_chunk_field_key(col: str, field_map: dict, sample_chunk: dict | None) -> tuple[str | None, str]:
    """
    概述：
        执行`_resolve_es_chunk_field_key`相关逻辑。
    
    参数：
    - `col`：参数 `col`，含义以当前调用链约定为准。
    - `field_map`：参数 `field_map`，含义以当前调用链约定为准。
    - `sample_chunk`：参数 `sample_chunk`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    tk_fm = _field_map_typed_key_for_column(field_map, col) if field_map else None
    if sample_chunk:
        if tk_fm and tk_fm in sample_chunk:
            return tk_fm, "field_map"
        probed = _probe_es_typed_key_for_column(col, sample_chunk)
        if probed:
            return probed, "probe" if not tk_fm else "probe_field_map_mismatch"
        if tk_fm:
            return tk_fm, "field_map_absent_on_chunk"
    if tk_fm:
        return tk_fm, "field_map"
    return None, "none"


def _value_to_meta_string(val) -> str | None:
    """
    概述：
        执行`_value_to_meta_string`相关逻辑。
    
    参数：
    - `val`：参数 `val`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if val is None:
        return None
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return str(val)


def _es_raw_field_key_from_typed(tk: str | None) -> str | None:
    """
    概述：
        执行`_es_raw_field_key_from_typed`相关逻辑。
    
    参数：
    - `tk`：参数 `tk`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not tk or not tk.endswith("_tks"):
        return None
    return tk[: -len("_tks")] + "_raw"


def _es_field_value_to_doc_metadata(val, *, from_tks_fallback: bool) -> str | None:
    """
    概述：
        执行`_es_field_value_to_doc_metadata`相关逻辑。
    
    参数：
    - `val`：参数 `val`，含义以当前调用链约定为准。
    - `from_tks_fallback`：参数 `from_tks_fallback`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if val is None:
        return None
    if from_tks_fallback and isinstance(val, list):
        parts = [str(x).strip() for x in val if x is not None and str(x).strip()]
        if not parts:
            return None
        return " ".join(parts)
    return _value_to_meta_string(val)


def aggregate_table_doc_metadata(chunks: list, task: dict) -> dict:
    """
    概述：
        执行`aggregate_table_doc_metadata`相关逻辑。
    
    参数：
    - `chunks`：分块列表。
    - `task`：任务字典或任务上下文。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    logging.debug(f"[TABLE_META_DEBUG] aggregate_table_doc_metadata called with {len(chunks)} chunks")
    eff = merge_table_parser_config_from_kb(task)
    mode = eff.get("table_column_mode") or "auto"
    if mode not in ("manual", "auto"):
        logging.debug(f"[TABLE_META_DEBUG] skip aggregate: table_column_mode={mode!r}")
        return {}
    roles = eff.get("table_column_roles") or {}
    table_column_names = eff.get("table_column_names") or []
    # Reload table_column_names from KB if 空 (分块() writes them during parse,。
    # but the 任务 snapshot may be 过期)
    if not table_column_names:
        kb_id = task.get("kb_id")
        if kb_id:
            try:
                KBS = _knowledgebase_service_cls()
                ok, kb = KBS.get_by_id(kb_id)
                if ok and kb:
                    fresh_names = (kb.parser_config or {}).get("table_column_names") or []
                    if fresh_names:
                        table_column_names = fresh_names
                        logging.debug(f"[TABLE_META_DEBUG] reloaded table_column_names from DB: {fresh_names}")
            except Exception as e:
                logging.debug(
                    "[TABLE_META_DEBUG] failed to reload table_column_names from DB: %s",
                    e,
                    exc_info=True,
                )
    if table_column_names:
        meta_cols = [col for col in table_column_names if roles.get(col, "both") in ("metadata", "both")]
    else:
        meta_cols = [c for c, r in roles.items() if r in ("metadata", "both")]
    if not meta_cols:
        logging.debug(f"[TABLE_META_DEBUG] skip aggregate: no metadata/both columns (table_column_names_present={bool(table_column_names)})")
        return {}
    fm = (task.get("kb_parser_config") or {}).get("field_map") or {}
    kb_id = task.get("kb_id")
    if not fm and kb_id:
        try:
            KBS = _knowledgebase_service_cls()
            ok, kb = KBS.get_by_id(kb_id)
            if ok and kb:
                fresh_pc = kb.parser_config or {}
                reloaded = fresh_pc.get("field_map") or {}
                if reloaded:
                    fm = reloaded
                    logging.debug(f"[TABLE_META_DEBUG] reloaded field_map from DB: {len(fm)} entries")
                else:
                    logging.debug("[TABLE_META_DEBUG] KB reload: parser_config has no field_map yet; will use ES key probe on chunk dicts if applicable")
        except Exception as e:
            logging.debug(
                "[TABLE_META_DEBUG] failed to reload field_map from DB: %s",
                e,
                exc_info=True,
            )
    if not fm and not (settings.DOC_ENGINE_INFINITY or settings.DOC_ENGINE_OCEANBASE):
        logging.debug(f"[TABLE_META_DEBUG] field_map empty on task snapshot — will use ES key probe on chunk dicts; kb_parser_config keys={list((task.get('kb_parser_config') or {}).keys())}")
    logging.debug(f"[TABLE_META_DEBUG] meta_cols={meta_cols}, field_map entries={len(fm)}, infinity={settings.DOC_ENGINE_INFINITY}, oceanbase={settings.DOC_ENGINE_OCEANBASE}")
    sample_ck = next((c for c in chunks if isinstance(c, dict)), None)
    if sample_ck:
        sk = [k for k in sample_ck.keys() if not (str(k).startswith("q_") and str(k).endswith("_vec"))][:50]
        logging.debug(f"[TABLE_META_DEBUG] first chunk non-vector keys (sample): {sk}")

    es_col_keys: dict[str, tuple[str | None, str]] = {}
    if not (settings.DOC_ENGINE_INFINITY or settings.DOC_ENGINE_OCEANBASE):
        for col in meta_cols:
            tk, src = _resolve_es_chunk_field_key(col, fm, sample_ck)
            es_col_keys[col] = (tk, src)
            logging.debug(f"[TABLE_META_DEBUG] column '{col}' -> ES key {tk!r} (source={src})")

    acc: dict[str, list] = {c: [] for c in meta_cols}

    for i, ck in enumerate(chunks):
        if not isinstance(ck, dict):
            continue
        if settings.DOC_ENGINE_INFINITY or settings.DOC_ENGINE_OCEANBASE:
            cd = ck.get("chunk_data")
            if not isinstance(cd, dict):
                continue
            for col in meta_cols:
                if col not in cd:
                    continue
                s = _value_to_meta_string(cd[col])
                if s is not None:
                    acc[col].append(s)
        else:
            for col in meta_cols:
                tk, _src = es_col_keys.get(col, (None, "none"))
                if not tk:
                    if i == 0:
                        logging.debug(f"[TABLE_META_DEBUG] no resolved ES key for column '{col}'")
                    continue
                raw_k = _es_raw_field_key_from_typed(tk)
                val = None
                from_tks = False
                if raw_k and raw_k in ck:
                    val = ck[raw_k]
                elif tk in ck:
                    val = ck[tk]
                    from_tks = tk.endswith("_tks")
                else:
                    if i == 0:
                        logging.debug(f"[TABLE_META_DEBUG] chunk missing ES field {tk!r}{' and ' + raw_k + ' (raw)' if raw_k else ''} for column '{col}'")
                    continue
                s = _es_field_value_to_doc_metadata(val, from_tks_fallback=from_tks)
                if s is not None:
                    acc[col].append(s)

    for col, vals in acc.items():
        logging.debug(
            "[TABLE_META_DEBUG] Column '%s' values found (count=%d)",
            col,
            len(vals),
        )

    out = {}
    for col, vals in acc.items():
        if vals:
            out[col] = dedupe_list(vals)
    logging.debug(f"[TABLE_META_DEBUG] aggregated metadata dict keys={list(out.keys())}, sizes={[len(v) for v in out.values()]}")
    return out
