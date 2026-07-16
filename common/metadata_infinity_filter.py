#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
Infinity 元数据过滤器下推（把筛选条件翻译成 Infinity SQL）
================================================================================

【这个文件是干什么的？】
  把 RAGFlow 的文档元数据过滤条件翻译成 Infinity 可执行的 SQL 过滤表达式。

【在项目中的角色】
  - 原本许多元数据筛选要在 Python 内存里逐条判断；这个模块让一部分条件可以“下推”到检索引擎执行。
  - 这样在知识库文档很多时，可以显著减少内存扫描和 Python 侧过滤开销。

【几个初学者需要知道的概念】
  - “下推（pushdown）”就是把本来在应用层做的过滤，尽量交给底层存储 / 检索引擎执行。
  - Infinity 这里的元数据字段是 JSON 结构，所以会用到 `JSON_EXTRACT_*`、`JSON_CONTAINS` 等函数。
  - 翻译器只负责“语法转换”，不负责实际执行查询。

【谁调用它？】
  - `DocMetadataService` 或其他需要按元数据条件筛文档 ID 的检索层逻辑。
================================================================================
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Sequence

_KEY_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_key(key: str, flt: Dict[str, Any]) -> None:
    """校验元数据键名，要求它看起来像一个标识符。"""
    if not _KEY_PATTERN.match(key):
        raise ValueError(f"invalid key format (must be identifier-like): {flt}")


SUPPORTED_OPERATORS: frozenset[str] = frozenset(
    {
        "=",
        "≠",
        ">",
        "<",
        "≥",
        "≤",
        "in",
        "not in",
        "contains",
        "not contains",
        "start with",
        "end with",
        "empty",
        "not empty",
    }
)

_RANGE_OPS: Dict[str, str] = {
    ">": ">",
    "<": "<",
    "≥": ">=",
    "≤": "<=",
}


class MetaFilterTranslator:
    """逐条把用户元数据过滤条件翻译成 Infinity SQL 片段。"""

    def translate(self, flt: Dict[str, Any]) -> str:
        """翻译单条过滤条件。"""
        op = flt.get("op")
        key = flt.get("key")
        value = flt.get("value")

        if not key or not isinstance(key, str):
            raise ValueError(f"filter is missing a string key: {flt}")
        _validate_key(key, flt)
        if op not in SUPPORTED_OPERATORS:
            raise ValueError(f"unknown operator: {op!r}, filter: {flt}")

        if op == "empty":
            return self._translate_empty(key)
        if op == "not empty":
            return self._translate_not_empty(key)
        if op == "=":
            return self._translate_equal(key, value, flt)
        if op == "≠":
            return self._translate_not_equal(key, value, flt)
        if op in _RANGE_OPS:
            return self._translate_range(key, op, value, flt)
        if op == "in":
            return self._translate_in(key, value, flt)
        if op == "not in":
            return self._translate_not_in(key, value, flt)
        if op == "contains":
            return self._translate_contains(key, value, flt)
        if op == "not contains":
            return self._translate_not_contains(key, value, flt)
        if op == "start with":
            return self._translate_start_with(key, value, flt)
        if op == "end with":
            return self._translate_end_with(key, value, flt)

        raise ValueError(f"no handler for operator: {op!r}, filter: {flt}")

    def _translate_empty(self, key: str) -> str:
        return f"JSON_EXTRACT_STRING(meta_fields, '$.{key}') = '\"\"'"

    def _translate_not_empty(self, key: str) -> str:
        return f"JSON_EXTRACT_STRING(meta_fields, '$.{key}') != '\"\"'"

    def _translate_equal(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        coerced = _coerce_scalar(value, flt)
        if isinstance(coerced, str):
            escaped = _escape_sql_string(coerced)
            return f"JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')"
        return f"JSON_CONTAINS(meta_fields, '$.{key}', {coerced})"

    def _translate_not_equal(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        coerced = _coerce_scalar(value, flt)
        if isinstance(coerced, str):
            escaped = _escape_sql_string(coerced)
            return f"NOT JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')"
        return f"NOT JSON_CONTAINS(meta_fields, '$.{key}', {coerced})"

    def _translate_range(self, key: str, op: str, value: Any, flt: Dict[str, Any]) -> str:
        coerced = _coerce_range_value(value, flt)
        sql_op = _RANGE_OPS.get(op, op)
        if isinstance(coerced, str):
            escaped = _escape_sql_string(coerced)
            return f"JSON_EXTRACT_STRING(meta_fields, '$.{key}') {sql_op} '{escaped}'"
        return f"JSON_EXTRACT_DOUBLE(meta_fields, '$.{key}') {sql_op} {coerced}"

    def _translate_in(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        members = _csv_or_list(value, flt)
        string_parts = []
        num_parts = []
        for m in members:
            # 与范围比较相同的强制转换规则，用于区分数字与字符串。
            coerced = _coerce_range_value(m, flt)
            if isinstance(coerced, (int, float)):
                num_parts.append(f"JSON_CONTAINS(meta_fields, '$.{key}', {coerced})")
            else:
                escaped = _escape_sql_string(coerced)
                string_parts.append(f"JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')")
        conditions = []
        if string_parts:
            conditions.append("(" + " OR ".join(string_parts) + ")")
        if num_parts:
            conditions.append("(" + " OR ".join(num_parts) + ")")
        return "(" + " OR ".join(conditions) + ")"

    def _translate_not_in(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        members = _csv_or_list(value, flt)
        string_parts = []
        num_parts = []
        for m in members:
            # 与范围比较相同的强制转换规则，用于区分数字与字符串。
            coerced = _coerce_range_value(m, flt)
            if isinstance(coerced, (int, float)):
                num_parts.append(f"NOT JSON_CONTAINS(meta_fields, '$.{key}', {coerced})")
            else:
                escaped = _escape_sql_string(coerced)
                string_parts.append(f"NOT JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')")
        conditions = []
        if string_parts:
            conditions.append("(" + " AND ".join(string_parts) + ")")
        if num_parts:
            conditions.append("(" + " AND ".join(num_parts) + ")")
        return " AND ".join(conditions)

    def _translate_contains(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        if not value and value != 0:
            raise ValueError(f"contains value is empty: {flt}")
        # 复用范围比较的转换逻辑，以识别数值。
        coerced = _coerce_range_value(value, flt)
        if isinstance(coerced, (int, float)):
            return f"JSON_CONTAINS(meta_fields, '$.{key}', {coerced})"
        escaped = _escape_sql_string(str(value))
        return f"JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')"

    def _translate_not_contains(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        text = _coerce_string(value, flt)
        escaped = _escape_sql_string(text)
        # 用 Infinity 的 JSON_CONTAINS 判断该值“不存在于 JSON 数组 / 字段中”。
        return f"NOT JSON_CONTAINS(meta_fields, '$.{key}', '\"{escaped}\"')"

    def _translate_start_with(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        text = _coerce_string(value, flt)
        escaped = _escape_sql_string(_escape_likeWildcards(text))
        return f"JSON_EXTRACT_STRING(meta_fields, '$.{key}') LIKE '{escaped}%'"

    def _translate_end_with(self, key: str, value: Any, flt: Dict[str, Any]) -> str:
        text = _coerce_string(value, flt)
        escaped = _escape_sql_string(_escape_likeWildcards(text))
        return f"JSON_EXTRACT_STRING(meta_fields, '$.{key}') LIKE '%{escaped}'"


def plan_pushdown(filters: Sequence[Dict[str, Any]], logic: str) -> List[str]:
    """先逐条翻译过滤条件，返回 Infinity SQL 片段列表。"""
    if logic not in {"and", "or"}:
        raise ValueError(f"unknown logic {logic!r}")
    translator = MetaFilterTranslator()
    return [translator.translate(flt) for flt in filters]


def build_infinity_filter(filters: Sequence[Dict[str, Any]], logic: str) -> str:
    """把多条过滤条件拼成完整的 Infinity WHERE 过滤表达式。"""
    if not filters:
        return "1=1"
    fragments = plan_pushdown(filters, logic)
    joiner = " AND " if logic == "and" else " OR "
    result = "(" + joiner.join(fragments) + ")"
    return result


def is_pushdown_supported(filters: Sequence[Dict[str, Any]]) -> bool:
    """快速判断一组条件是否具备 Infinity 下推的基本形态。"""
    for flt in filters:
        op = flt.get("op")
        if op not in SUPPORTED_OPERATORS:
            return False
        if not isinstance(flt.get("key"), str) or not flt.get("key"):
            return False
    return True


def extract_doc_ids(df) -> List[str]:
    """从 Infinity 查询结果 DataFrame 中提取文档 ID。"""
    if df is None or not hasattr(df, "iterrows"):
        return []
    return [str(row["id"]) for _, row in df.iterrows() if "id" in row]


# ---------------------------------------------------------------------------
# 值强制转换辅助函数
# ---------------------------------------------------------------------------


def _coerce_scalar(value: Any, flt: Dict[str, Any]) -> Any:
    """把标量比较值尽量解析成数字 / 布尔值，否则保留为字符串。"""
    if value is None:
        raise ValueError(f"scalar comparison value is None: {flt}")
    if isinstance(value, (list, dict)):
        raise ValueError(f"scalar comparison value is non-scalar: {flt}")
    try:
        parsed = ast.literal_eval(str(value).strip())
        if isinstance(parsed, (int, float, bool)):
            return parsed
    except Exception:
        pass
    return str(value)


def _coerce_range_value(value: Any, flt: Dict[str, Any]) -> Any:
    """把范围比较值尽量解析为数值；解析失败时按字符串处理。"""
    if value is None:
        raise ValueError(f"range comparison value is None: {flt}")
    try:
        parsed = ast.literal_eval(str(value).strip())
        if isinstance(parsed, (int, float)):
            return parsed
    except Exception:
        pass
    return str(value)


def _coerce_string(value: Any, flt: Dict[str, Any]) -> str:
    """确保字符串类操作拿到的是非空标量字符串。"""
    if value is None:
        raise ValueError(f"string-operator value is None: {flt}")
    if isinstance(value, (list, dict)):
        raise ValueError(f"string-operator value must be a scalar: {flt}")
    s = str(value)
    if not s:
        raise ValueError(f"string-operator value is empty: {flt}")
    return s


def _csv_or_list(value: Any, flt: Dict[str, Any]) -> List[Any]:
    """把 `in / not in` 的输入统一解析成成员列表。"""
    if value is None:
        raise ValueError(f"membership value is None: {flt}")
    if isinstance(value, (list, tuple)):
        members = list(value)
    elif isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            parsed = value
        if isinstance(parsed, (list, tuple)):
            members = list(parsed)
        else:
            members = [m.strip() for m in value.split(",") if m.strip()]
    else:
        members = [value]
    if not members:
        raise ValueError(f"membership value resolved to empty list: {flt}")
    normalised: List[Any] = []
    for m in members:
        if isinstance(m, str):
            normalised.append(m.lower().strip())
        else:
            normalised.append(m)
    return normalised


def _escape_sql_string(s: str) -> str:
    """转义 SQL 单引号。"""
    return s.replace("'", "''")


def _escape_likeWildcards(text: str) -> str:
    """转义 LIKE 语法中的通配符 `%` 与 `_`。"""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
