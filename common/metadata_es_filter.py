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
Elasticsearch 元数据过滤器下推（把筛选条件翻译成 ES DSL）
================================================================================

【这个文件是干什么的？】
  把 RAGFlow 的文档元数据过滤条件翻译成 Elasticsearch 可执行的 DSL 查询。

【在项目中的角色】
  - 传统 `common.metadata_utils.meta_filter` 会把所有元数据拉到 Python 内存里再逐条判断。
    小规模知识库可以接受，但文档很多时会明显变慢。
  - 这个模块的目标是把“语义等价”的过滤条件下推到 ES，让搜索引擎先筛出 doc_id。

【几个初学者需要知道的概念】
  - ES DSL 是 Elasticsearch 的 JSON 查询语言。
  - “下推（pushdown）”能提升性能，但前提是翻译后语义不能偷偷变化。
  - 一旦条件无法安全翻译，本模块会抛出 `UnsupportedMetaFilter`，让调用方回退到内存过滤。

【谁调用它？】
  - 元数据查询服务、文档检索层、需要按 metadata 条件筛文档的知识库查询逻辑。
================================================================================
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

# 文档元数据在 ES 索引里的字段前缀。用户自定义元数据都会落在
# `meta_fields.<key>` 下，对应 `conf/doc_meta_es_mapping.json` 的动态映射。
META_FIELDS_PREFIX = "meta_fields"

# 严格匹配 `YYYY-MM-DD` 日期格式，和旧的内存过滤路径保持一致。
# 若类型不匹配（例如字符串 vs 日期、列表 vs 标量），则宁可回退到内存逻辑，也不猜测 ES 该如何强转。
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# 旧版元数据过滤器暴露的所有运算符。只要落在集合外，就说明上游有 bug，
# 应该显式暴露出来，而不是悄悄 no-op。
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

# RAGFlow 运算符到 ES range 比较符的映射。
_RANGE_OPS: Dict[str, str] = {
    ">": "gt",
    "<": "lt",
    "≥": "gte",
    "≤": "lte",
}

# 这些“负向运算符”在多值元数据字段上的语义，与旧 `meta_filter` 不完全等价。
# 旧路径会逐个 value bucket 判断，所以当字段值为 `[a, b]` 时，文档会匹配 `≠ a`
# （因为 `b` 满足条件）；而 ES 的 `must_not term: a` 会直接把整篇文档排除。
# 在无法廉价证明字段一定是单值的前提下，这些运算符一律不下推，交给内存回退处理。
# 注意：`not contains` 不在此集合里，因为 `all(not contains)` 等价于 `not any(contains)`，
# 对单值 / 多值字段都能保持与旧逻辑一致。
MULTIVALUE_UNSAFE_NEGATIVE_OPS: frozenset[str] = frozenset({"≠", "not in"})


class UnsupportedMetaFilter(Exception):
    """
    表示某个元数据过滤条件无法被安全表达成 ES DSL。

    异常对象会带上失败的过滤条件，便于调用方记录精确原因，并无损回退到内存过滤。
    """

    def __init__(self, reason: str, filter_clause: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.filter_clause = filter_clause


@dataclass
class TranslatedFilter:
    """
    表示一条用户过滤条件被翻译后，对 ES `bool` 子句的贡献。

    某些需要“字段存在”作为前提的条件（如 `≠`、`not in`、范围比较、`not contains`）
    会把 `exists` 放进 `must`，把真正的排斥条件放进 `must_not`。
    纯正向条件则只会填充 `must`。
    """

    must: List[Dict[str, Any]] = field(default_factory=list)
    must_not: List[Dict[str, Any]] = field(default_factory=list)

    def to_clauses(self) -> List[Dict[str, Any]]:
        """
        压缩成该过滤条件应贡献给父级 `bool` 的 ES 子句。

        只要有内容，始终保持“原子性”：
        - 多个 `must` 子句会包进自己的 `bool`，防止在父级 `should` 场景里被拆开匹配一半。
        - 含 `must_not` 的条件同样必须包裹，避免与兄弟条件 OR 时语义失真。
        """
        if not self.must and not self.must_not:
            return []
        if not self.must_not:
            if len(self.must) == 1:
                return list(self.must)
            # 多子句的正向过滤要保持原子性，尤其在 OR 父节点下。
            return [{"bool": {"must": list(self.must)}}]
        return [{"bool": {"must": list(self.must), "must_not": list(self.must_not)}}]


@dataclass
class MetaFilterPushdownPlan:
    """整份 RAGFlow 元数据过滤请求对应的 ES 组合查询计划。"""

    logic: str
    translated: List[TranslatedFilter] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.translated

    def to_query(self, kb_ids: Sequence[str]) -> Dict[str, Any]:
        """
        渲染完整 ES 查询体，并限定在给定知识库 ID 范围内。

        KB 约束始终用 `terms`，这样无论传入多少个知识库都无需改调用方逻辑。
        """
        kb_clause = {"terms": {"kb_id": list(kb_ids)}}

        if self.is_empty():
            return {"query": {"bool": {"filter": [kb_clause]}}}

        sub_clauses = [t.to_clauses() for t in self.translated]
        flat_clauses: List[Dict[str, Any]] = [c for group in sub_clauses for c in group]

        if self.logic == "or":
            inner = {
                "bool": {
                    "should": flat_clauses,
                    "minimum_should_match": 1,
                }
            }
        else:
            inner = {"bool": {"must": flat_clauses}}

        return {
            "query": {
                "bool": {
                    "filter": [kb_clause, inner],
                }
            }
        }


class MetaFilterTranslator:
    """
    逐条把用户过滤条件翻译成 ES DSL 片段。

    本身几乎无状态，可按请求临时创建，也可在模块级复用。
    """

    def __init__(self, prefix: str = META_FIELDS_PREFIX) -> None:
        self.prefix = prefix

    def field_name(self, key: str) -> str:
        """拼出用户元数据键对应的 ES dotted field path。"""
        return f"{self.prefix}.{key}"

    def translate(self, flt: Dict[str, Any]) -> TranslatedFilter:
        """
        把单条过滤字典翻译成 ES `bool` 子句。

        对不合法输入、未知运算符，或旧内存逻辑有特殊语义的组合，会抛出
        `UnsupportedMetaFilter`，让调用方明确回退。
        """
        op = flt.get("op")
        key = flt.get("key")
        value = flt.get("value")

        if not key or not isinstance(key, str):
            raise UnsupportedMetaFilter("filter is missing a string key", flt)
        if op not in SUPPORTED_OPERATORS:
            raise UnsupportedMetaFilter(f"unknown operator {op!r}", flt)

        field_path = self.field_name(key)

        if op == "empty":
            return self._translate_empty(field_path)
        if op == "not empty":
            return self._translate_not_empty(field_path)
        if op == "=":
            return self._translate_equal(field_path, value, flt)
        if op == "≠":
            return self._translate_not_equal(field_path, value, flt)
        if op in _RANGE_OPS:
            return self._translate_range(field_path, op, value, flt)
        if op == "in":
            return self._translate_in(field_path, value, flt)
        if op == "not in":
            return self._translate_not_in(field_path, value, flt)
        if op == "contains":
            return self._translate_contains(field_path, value, flt)
        if op == "not contains":
            return self._translate_not_contains(field_path, value, flt)
        if op == "start with":
            return self._translate_start_with(field_path, value, flt)
        if op == "end with":
            return self._translate_end_with(field_path, value, flt)

        raise UnsupportedMetaFilter(f"no handler for operator {op!r}", flt)

    def _translate_empty(self, field_path: str) -> TranslatedFilter:
        # “empty” 对应旧内存逻辑里的 `not input`：字段不存在，或者值为空字符串都算空。
        # 空字符串要查 `.keyword` 子字段，因为 analyzed text 字段会在分词时丢掉空值。
        return TranslatedFilter(
            must=[
                {
                    "bool": {
                        "should": [
                            {"bool": {"must_not": [{"exists": {"field": field_path}}]}},
                            {"term": {_keyword_path(field_path): ""}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            ]
        )

    def _translate_not_empty(self, field_path: str) -> TranslatedFilter:
        return TranslatedFilter(
            must=[{"exists": {"field": field_path}}],
            must_not=[{"term": {_keyword_path(field_path): ""}}],
        )

    def _translate_equal(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        coerced = _coerce_scalar(value, flt)
        return TranslatedFilter(must=[_term_or_match(field_path, coerced)])

    def _translate_not_equal(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        coerced = _coerce_scalar(value, flt)
        return TranslatedFilter(
            must=[{"exists": {"field": field_path}}],
            must_not=[_term_or_match(field_path, coerced)],
        )

    def _translate_range(self, field_path: str, op: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        coerced = _coerce_range_value(value, flt)
        return TranslatedFilter(
            must=[
                {"exists": {"field": field_path}},
                {"range": {field_path: {_RANGE_OPS[op]: coerced}}},
            ]
        )

    def _translate_in(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        members = _csv_or_list(value, flt)
        return TranslatedFilter(must=[_terms_string_or_numeric(field_path, members)])

    def _translate_not_in(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        members = _csv_or_list(value, flt)
        return TranslatedFilter(
            must=[{"exists": {"field": field_path}}],
            must_not=[_terms_string_or_numeric(field_path, members)],
        )

    def _translate_contains(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        text = _coerce_string(value, flt)
        return TranslatedFilter(must=[_wildcard(field_path, f"*{_escape_wildcard(text)}*")])

    def _translate_not_contains(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        text = _coerce_string(value, flt)
        return TranslatedFilter(
            must=[{"exists": {"field": field_path}}],
            must_not=[_wildcard(field_path, f"*{_escape_wildcard(text)}*")],
        )

    def _translate_start_with(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        text = _coerce_string(value, flt)
        return TranslatedFilter(must=[{"prefix": {_keyword_path(field_path): {"value": text, "case_insensitive": True}}}])

    def _translate_end_with(self, field_path: str, value: Any, flt: Dict[str, Any]) -> TranslatedFilter:
        text = _coerce_string(value, flt)
        return TranslatedFilter(must=[_wildcard(field_path, f"*{_escape_wildcard(text)}")])


def build_meta_filter_query(
    filters: Sequence[Dict[str, Any]],
    logic: str,
    kb_ids: Sequence[str],
    translator: Optional[MetaFilterTranslator] = None,
) -> Dict[str, Any]:
    """
    顶层辅助函数：翻译所有过滤条件，并渲染完整 ES 查询体。

    只要任意一条条件无法表达，就会抛出 `UnsupportedMetaFilter`。
    """
    plan = plan_pushdown(filters, logic, translator=translator)
    return plan.to_query(kb_ids)


def plan_pushdown(
    filters: Sequence[Dict[str, Any]],
    logic: str,
    translator: Optional[MetaFilterTranslator] = None,
) -> MetaFilterPushdownPlan:
    """
    逐条翻译过滤条件，得到组合后的查询计划。

    之所以与 `build_meta_filter_query` 分开，是为了让调用方在真正绑定 KB 范围前，
    还能检查或增强这份 plan。
    """
    if logic not in {"and", "or"}:
        raise UnsupportedMetaFilter(f"unknown logic {logic!r}")

    t = translator or MetaFilterTranslator()
    plan = MetaFilterPushdownPlan(logic=logic)
    for flt in filters:
        plan.translated.append(t.translate(flt))
    return plan


def is_pushdown_supported(filters: Sequence[Dict[str, Any]]) -> bool:
    """
    快速预检查：这批过滤条件看起来是否具备可翻译性。

    路由层可用它跳过更重的 `plan_pushdown()`，在明显不能下推时直接选择内存过滤。
    """
    for flt in filters:
        op = flt.get("op")
        if op not in SUPPORTED_OPERATORS:
            return False
        if op in MULTIVALUE_UNSAFE_NEGATIVE_OPS:
            return False
        if not isinstance(flt.get("key"), str) or not flt.get("key"):
            return False
    return True


def extract_doc_ids(es_response: Dict[str, Any]) -> List[str]:
    """
    从形如 `{hits:{hits:[...]}}` 的 ES 响应里抽取 doc_id。

    同时兼容 dict 风格 ES 7+ 响应，以及 elasticsearch Python client 返回的
    `ObjectApiResponse` 被转成 dict-like 后的访问方式。
    """
    hits_root = es_response.get("hits") if isinstance(es_response, dict) else None
    if not hits_root:
        try:
            hits_root = es_response["hits"]
        except Exception:
            return []

    raw_hits: Iterable[Dict[str, Any]]
    if isinstance(hits_root, dict):
        raw_hits = hits_root.get("hits", []) or []
    else:
        raw_hits = []

    out: List[str] = []
    for hit in raw_hits:
        if not isinstance(hit, dict):
            continue
        # 元数据写入器会把 `id` 镜像进 `_source`，但 `_id` 才是规范标识，
        # 优先取 `_id`，这样即使 source 字段名将来调整也不受影响。
        doc_id = hit.get("_id")
        if not doc_id:
            source = hit.get("_source") or {}
            doc_id = source.get("id") or source.get("doc_id")
        if doc_id:
            out.append(str(doc_id))
    return out


# ---------------------------------------------------------------------------
# 值强制转换辅助函数
# ---------------------------------------------------------------------------


def _coerce_scalar(value: Any, flt: Dict[str, Any]) -> Any:
    """
    复刻旧 `meta_filter` 里 `ast.literal_eval` 再 `str.lower()` 的处理顺序。

    旧的内存过滤会尽量把字符串解析成 Python literal（例如 `"5"` -> `5`），
    然后把字符串转成小写。ES `term` 查询若不做同样强转，数值字段就会对不上。
    """
    if value is None:
        raise UnsupportedMetaFilter("scalar comparison value is None", flt)
    if isinstance(value, (list, dict)):
        raise UnsupportedMetaFilter("scalar comparison value is non-scalar", flt)

    s = str(value).strip()
    if _DATE_RE.match(s):
        return s
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        parsed = s
    if isinstance(parsed, str):
        return parsed.lower()
    if isinstance(parsed, (int, float, bool)):
        return parsed
    return s.lower()


def _coerce_range_value(value: Any, flt: Dict[str, Any]) -> Any:
    """
    范围比较允许日期原样通过，数字尽量 `literal_eval` 成真正数值。

    若字符串既不是数字也不是 ISO 日期，则按原字符串交给 ES；
    这与旧内存逻辑在 `literal_eval` 失败后的行为最接近。
    """
    if value is None:
        raise UnsupportedMetaFilter("range comparison value is None", flt)
    s = str(value).strip()
    if _DATE_RE.match(s):
        return s
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        return s
    if isinstance(parsed, (int, float)):
        return parsed
    return s


def _coerce_string(value: Any, flt: Dict[str, Any]) -> str:
    """字符串类运算符（contains / start with / end with）要求拿到非空标量字符串。"""
    if value is None:
        raise UnsupportedMetaFilter("string-operator value is None", flt)
    if isinstance(value, (list, dict)):
        raise UnsupportedMetaFilter("string-operator value must be a scalar", flt)
    s = str(value)
    if not s:
        raise UnsupportedMetaFilter("string-operator value is empty", flt)
    return s


def _csv_or_list(value: Any, flt: Dict[str, Any]) -> List[Any]:
    """
    `in / not in` 的输入既可以是真正的列表，也可以是逗号分隔字符串。

    为了和旧内存路径一致，这里也会先尝试 `ast.literal_eval`，然后统一 trim 并把字符串转小写。
    """
    if value is None:
        raise UnsupportedMetaFilter("membership value is None", flt)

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
        raise UnsupportedMetaFilter("membership value resolved to empty list", flt)

    normalised: List[Any] = []
    for m in members:
        if isinstance(m, str):
            normalised.append(m.lower().strip())
        else:
            normalised.append(m)
    return normalised


def _keyword_path(field_path: str) -> str:
    """
    精确匹配字符串时应走的 `.keyword` 子字段。

    `meta_fields` 下的动态映射会把字符串建成 `text + keyword` 多字段。
    若把 `term / terms / prefix / wildcard` 打在 analyzed text 字段上，多词短语会被拆成 token，
    语义就和旧 `meta_filter` 的“整串比较”不一致了。
    """
    return f"{field_path}.keyword"


def _term_or_match(field_path: str, value: Any) -> Dict[str, Any]:
    """
    构造精确匹配子句，并兼顾动态映射的字段类型。

    - 字符串：走 `.keyword`，并开启 `case_insensitive`
    - 数值 / 布尔：直接打在父字段上，因为这类字段没有 `.keyword`
    """
    if isinstance(value, str):
        return {
            "term": {
                _keyword_path(field_path): {
                    "value": value,
                    "case_insensitive": True,
                }
            }
        }
    return {"term": {field_path: value}}


def _terms_string_or_numeric(field_path: str, members: List[Any]) -> Dict[str, Any]:
    """
    构造 `in / not in` 对应的 ES 片段，并按成员类型决定实现方式。

    ES `terms` 不支持 `case_insensitive`，所以字符串成员必须展开成多个 `term should`；
    纯数值 / 布尔成员则继续用更便宜的 `terms`。
    """
    if all(not isinstance(m, str) for m in members):
        return {"terms": {field_path: members}}
    return {
        "bool": {
            "should": [_term_or_match(field_path, m) for m in members],
            "minimum_should_match": 1,
        }
    }


def _wildcard(field_path: str, pattern: str) -> Dict[str, Any]:
    """
    把 wildcard 查询打到 `.keyword` 子字段，保证是对原始完整字符串做匹配。

    如果直接打在 analyzed text 字段上，就会落到 token 级搜索，与旧 `str.find` 语义不一致。
    """
    return {
        "wildcard": {
            _keyword_path(field_path): {
                "value": pattern,
                "case_insensitive": True,
            }
        }
    }


def _escape_wildcard(text: str) -> str:
    """转义 ES wildcard 的两个元字符 `*` 和 `?`，让用户输入保持字面含义。"""
    return text.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")
