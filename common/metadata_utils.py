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
元数据过滤与 Schema 工具（手工过滤、自动过滤、结构规范化）
================================================================================

【这个文件是干什么的？】
  负责把元数据过滤条件转换成内部格式、在内存中执行过滤、调用 LLM 自动生成过滤条件，
  并提供 metadata schema 的构造与规范化能力。

【在项目中的角色】
  - 是“按文档元数据筛选 doc_ids”这条链路的公共入口。
  - 既支持纯 Python 内存过滤，也支持在有 `kb_ids` 时尝试把条件下推到 ES/Infinity。

【几个初学者需要知道的概念】
  - metadata filter 可以来自手动配置，也可以让 LLM 根据问题自动生成。
  - “下推”能提升性能，但不是所有条件都能安全翻译到底层引擎，因此保留内存回退路径。
  - JSON Schema 用来描述“一个对象应该有哪些字段、字段类型是什么”。

【谁调用它？】
  - 检索层、问答链路、需要根据元数据筛文档的知识库查询流程。
================================================================================
"""

import ast
import logging
from typing import Any, Callable, Dict

import json_repair


def convert_conditions(metadata_condition):
    """把前端 / LLM 产出的条件格式转换成内部统一的 `{op,key,value}` 结构。"""
    if metadata_condition is None:
        metadata_condition = {}
    op_mapping = {"is": "=", "not is": "≠", ">=": "≥", "<=": "≤", "!=": "≠"}
    return [{"op": op_mapping.get(cond["comparison_operator"], cond["comparison_operator"]), "key": cond["name"], "value": cond["value"]} for cond in metadata_condition.get("conditions", [])]


def meta_filter(metas: dict, filters: list[dict], logic: str = "and"):
    """
    在 Python 内存里执行元数据过滤，返回匹配到的 doc_id 列表。

    `metas` 的结构通常是：
    `metadata_key -> {metadata_value -> [doc_id, ...]}`
    """
    doc_ids = None

    def normalize_string_values(value):
        if isinstance(value, str):
            return value.lower()
        if isinstance(value, list):
            return [item.lower() if isinstance(item, str) else item for item in value]
        return value

    def filter_out(v2docs, operator, value):
        ids = []
        for input, docids in v2docs.items():
            if operator in ["=", "≠", ">", "<", "≥", "≤"]:
                # 先判断是否是 YYYY-MM-DD 日期格式，以便走日期比较分支。
                input_str = str(input).strip()
                value_str = str(value).strip()

                # 严格识别日期格式：YYYY-MM-DD。
                is_input_date = len(input_str) == 10 and input_str[4] == "-" and input_str[7] == "-" and input_str[:4].isdigit() and input_str[5:7].isdigit() and input_str[8:10].isdigit()

                is_value_date = len(value_str) == 10 and value_str[4] == "-" and value_str[7] == "-" and value_str[:4].isdigit() and value_str[5:7].isdigit() and value_str[8:10].isdigit()

                if is_value_date:
                    # 查询值是日期：只有数据本身也是日期格式时才做比较。
                    if is_input_date:
                        input = input_str
                        value = value_str
                    else:
                        # 数据不是日期格式：这条记录直接视为不匹配。
                        continue
                else:
                    # 查询值不是日期：沿用原先的 literal_eval 比较逻辑。
                    try:
                        if isinstance(input, list):
                            input = input[0]
                        input = ast.literal_eval(input)
                        value = ast.literal_eval(value)
                    except Exception:
                        pass

                    # 字符串比较统一转小写，减少大小写差异带来的影响。
                    if isinstance(input, str):
                        input = input.lower()
                    if isinstance(value, str):
                        value = value.lower()
            else:
                # 非比较类运算符沿用原先逻辑，对字符串 / 列表统一做小写规范化。
                input = normalize_string_values(input)
                value = normalize_string_values(value)

            matched = False
            try:
                if operator == "contains":
                    matched = str(input).find(value) >= 0 if not isinstance(input, list) else any(str(i).find(value) >= 0 for i in input)
                elif operator == "not contains":
                    matched = str(input).find(value) == -1 if not isinstance(input, list) else all(str(i).find(value) == -1 for i in input)
                elif operator == "in":
                    matched = input in value if not isinstance(input, list) else all(i in value for i in input)
                elif operator == "not in":
                    matched = input not in value if not isinstance(input, list) else all(i not in value for i in input)
                elif operator == "start with":
                    matched = str(input).lower().startswith(str(value).lower()) if not isinstance(input, list) else "".join([str(i).lower() for i in input]).startswith(str(value).lower())
                elif operator == "end with":
                    matched = str(input).lower().endswith(str(value).lower()) if not isinstance(input, list) else "".join([str(i).lower() for i in input]).endswith(str(value).lower())
                elif operator == "empty":
                    matched = not input
                elif operator == "not empty":
                    matched = bool(input)
                elif operator == "=":
                    matched = input == value
                elif operator == "≠":
                    matched = input != value
                elif operator == ">":
                    matched = input > value
                elif operator == "<":
                    matched = input < value
                elif operator == "≥":
                    matched = input >= value
                elif operator == "≤":
                    matched = input <= value
            except Exception:
                pass

            if matched:
                ids.extend(docids)
        return ids

    for f in filters:
        k = f["key"]
        if k not in metas:
            # 指定 key 根本不存在时，直接视为不匹配。
            ids = []
        else:
            v2docs = metas[k]
            ids = filter_out(v2docs, f["op"], f["value"])

        if doc_ids is None:
            doc_ids = set(ids)
        else:
            if logic == "and":
                doc_ids = doc_ids & set(ids)
                if not doc_ids:
                    logging.debug(f"meta_filter filters={filters}, logic={logic}, early return []")
                    return []
            else:
                doc_ids = doc_ids | set(ids)
    return list(doc_ids or [])


async def apply_meta_data_filter(
    meta_data_filter: dict | None,
    metas: dict | None = None,
    question: str = "",
    chat_mdl: Any = None,
    base_doc_ids: list[str] | None = None,
    manual_value_resolver: Callable[[dict], dict] | None = None,
    kb_ids: list[str] | None = None,
    metas_loader: Callable[[], dict] | None = None,
) -> list[str] | None:
    """
    应用元数据过滤规则，并返回过滤后的 `doc_ids`。

    `meta_data_filter` 支持三种模式：
    - `auto`：通过 LLM 自动生成过滤条件
    - `semi_auto`：仅围绕指定 metadata key 生成条件
    - `manual`：直接使用给定条件过滤

    当提供了 `kb_ids` 时，会优先尝试把过滤条件下推到 ES / Infinity，
    而不是在 Python 里遍历整份 `metas`。
    """
    from rag.prompts.generator import gen_meta_filter  # 挪到函数内，避免循环导入

    doc_ids = list(base_doc_ids) if base_doc_ids else []

    if not meta_data_filter:
        return doc_ids

    method = meta_data_filter.get("method")

    # 懒加载元数据：只有真正需要内存过滤或给 LLM 提供上下文时才取值。
    cached_metas: dict | None = metas

    def _get_metas() -> dict:
        nonlocal cached_metas
        if cached_metas is None:
            cached_metas = metas_loader() if metas_loader else {}
        return cached_metas

    def _run_metadata_filter(conditions: list[dict], logic: str) -> list[str]:
        """优先尝试 ES / Infinity 下推；不行时回退到内存过滤。"""
        if conditions and kb_ids:
            try:
                from api.db.services.doc_metadata_service import DocMetadataService

                doc_ids = DocMetadataService.filter_doc_ids_by_meta_pushdown(kb_ids, conditions, logic)
                logging.debug(f"Doc ids filtered by metadata: {doc_ids}")
                if doc_ids is not None:
                    return doc_ids
            except Exception as e:
                logging.error(f"Metadata filter push down errored: {e}")

        # 下推失败或不适用时，回退到内存过滤。
        logging.debug("Metadata filter falls back to in-memory filter")
        return meta_filter(_get_metas(), conditions, logic)

    if method == "auto":
        filters: dict = await gen_meta_filter(chat_mdl, _get_metas(), question)
        logging.debug(f"Metadata filter(auto) generated: {filters}")
        doc_ids.extend(_run_metadata_filter(filters["conditions"], filters.get("logic", "and")))
        if not doc_ids:
            return None
    elif method == "semi_auto":
        selected_keys = []
        constraints = {}
        for item in meta_data_filter.get("semi_auto", []):
            if isinstance(item, str):
                selected_keys.append(item)
            elif isinstance(item, dict):
                key = item.get("key")
                op = item.get("op")
                selected_keys.append(key)
                if op:
                    constraints[key] = op

        if selected_keys:
            current_metas = _get_metas()
            filtered_metas = {key: current_metas[key] for key in selected_keys if key in current_metas}
            if filtered_metas:
                filters: dict = await gen_meta_filter(chat_mdl, filtered_metas, question, constraints=constraints)
                logging.debug(f"Metadata filter(semi_auto) generated: {filters}")
                doc_ids.extend(_run_metadata_filter(filters["conditions"], filters.get("logic", "and")))
                if not doc_ids:
                    return None
    elif method == "manual":
        filters = meta_data_filter.get("manual", [])
        if manual_value_resolver:
            filters = [manual_value_resolver(flt) for flt in filters]
        logging.debug(f"Metadata filter(manual): {filters}")
        doc_ids.extend(_run_metadata_filter(filters, meta_data_filter.get("logic", "and")))
        if filters and not doc_ids:
            doc_ids = ["-999"]

    logging.debug(f"apply_meta_data_filter meta_filter={meta_data_filter}, returning doc_ids={doc_ids}")
    return doc_ids


def _try_meta_pushdown(
    kb_ids: list[str],
    conditions: list[dict],
    logic: str,
) -> list[str] | None:
    """
    尝试走 ES 下推路径；若不适用则返回 `None`，让调用方回退到内存过滤。

    这里对 `DocMetadataService` 做懒导入，保证本模块在未完整接入 API / DB 层的测试环境里也可单独使用。
    """
    try:
        from api.db.services.doc_metadata_service import DocMetadataService
    except Exception as e:
        logging.debug(f"[apply_meta_data_filter] push-down disabled, import failed: {e}")
        return None
    try:
        return DocMetadataService.filter_doc_ids_by_meta_pushdown(kb_ids, conditions, logic)
    except Exception as e:
        logging.warning(f"[apply_meta_data_filter] push-down errored, falling back: {e}")
        return None


def dedupe_list(values: list) -> list:
    """按字符串形式去重，并保留原有顺序。"""
    seen = set()
    deduped = []
    for item in values:
        key = str(item)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def update_metadata_to(metadata, meta):
    """
    把新的元数据合并进已有 metadata 结构中。

    - 支持 `meta` 是字符串（尝试修复并解析 JSON）
    - 只接受字符串或字符串列表作为值
    - 对列表值做去重
    """
    if not meta:
        return metadata
    if isinstance(meta, str):
        try:
            meta = json_repair.loads(meta)
        except Exception:
            logging.error("Meta data format error.")
            return metadata
    if not isinstance(meta, dict):
        return metadata

    for k, v in meta.items():
        if isinstance(v, list):
            v = [vv for vv in v if isinstance(vv, str)]
            if not v:
                continue
            v = dedupe_list(v)
        if not isinstance(v, list) and not isinstance(v, str):
            continue
        if k not in metadata:
            metadata[k] = v
            continue
        if isinstance(metadata[k], list):
            if isinstance(v, list):
                metadata[k].extend(v)
            else:
                metadata[k].append(v)
            metadata[k] = dedupe_list(metadata[k])
        else:
            metadata[k] = v

    return metadata


def metadata_schema(metadata: dict | list | None) -> Dict[str, Any]:
    """把 metadata 描述列表转换成 JSON Schema 的 `properties` 结构。"""
    if not metadata:
        return {}
    properties = {}

    for item in metadata:
        key = item.get("key")
        if not key:
            continue

        prop_schema = {"description": item.get("description", "")}
        if "enum" in item and item["enum"]:
            prop_schema["enum"] = item["enum"]
            prop_schema["type"] = "string"

        properties[key] = prop_schema

    json_schema = {
        "type": "object",
        "properties": properties,
    }

    json_schema["additionalProperties"] = False
    return json_schema


def _is_json_schema(obj: dict) -> bool:
    """粗略判断对象是否已经是 JSON Schema 结构。"""
    if not isinstance(obj, dict):
        return False
    if "$schema" in obj:
        return True
    return obj.get("type") == "object" and isinstance(obj.get("properties"), dict)


def _is_metadata_list(obj: list) -> bool:
    """判断对象是否像 metadata 描述列表。"""
    if not isinstance(obj, list) or not obj:
        return False
    for item in obj:
        if not isinstance(item, dict):
            return False
        key = item.get("key")
        if not isinstance(key, str) or not key:
            return False
        if "enum" in item and item["enum"] is not None and not isinstance(item["enum"], list):
            return False
        if "description" in item and item["description"] is not None and not isinstance(item["description"], str):
            return False
        if "descriptions" in item and item["descriptions"] is not None and not isinstance(item["descriptions"], str):
            return False
    return True


def turn2jsonschema(obj: dict | list) -> Dict[str, Any]:
    """把 JSON Schema 或 metadata 描述列表统一转换成标准 JSON Schema。"""
    if isinstance(obj, dict) and _is_json_schema(obj):
        return obj
    if isinstance(obj, list) and _is_metadata_list(obj):
        normalized = []
        for item in obj:
            description = item.get("description") or item.get("descriptions") or ""
            normalized_item = {
                "key": item.get("key"),
                "description": description,
            }
            if "enum" in item and item["enum"] is not None:
                normalized_item["enum"] = item["enum"]
            normalized.append(normalized_item)
        return metadata_schema(normalized)
    return {}
