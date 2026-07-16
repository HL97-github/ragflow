"""
================================================================================
ListOperations 组件（对列表做取值、切片、过滤、排序和去重）
================================================================================

【这个文件是干什么的？】
  定义 ListOperations 节点，用来处理列表类型变量，支持取第 N 项、取前 N 项、取后 N 项、
  按条件过滤、排序以及去重等常见操作。

【在项目中的角色】
  - 它是 Agent 工作流中的基础数据处理组件，通常位于消息抽取、工具结果清洗、批量节点前后，
    用来把列表结果规整成下游需要的形态。
  - 和 `DataOperations` 相比，这里更聚焦“列表层面”的操作，而不是对象字段层面的改写。

【几个初学者需要知道的概念】
  - `strict`：严格模式。开启后，像 `nth/head/tail` 这类操作一旦索引越界就直接报错；
    不开启时通常返回空结果。
  - `sort_by`：当列表元素是字典时，指定按哪些字段排序；不指定时走兼容的默认排序逻辑。
  - `drop_duplicates`：依赖 `_hashable()` 把列表/字典递归转成可哈希结构，才能放进 `set`
    判断是否重复。

【谁调用它？】
  - 由 Agent 画布运行时调用 `_invoke()`。
  - 上游需要提供一个列表变量；下游从 `result`、`first`、`last` 等输出继续消费。
================================================================================
"""

from abc import ABC
import os
from agent.component.base import ComponentBase, ComponentParamBase
from api.utils.api_utils import timeout


class ListOperationsParam(ComponentParamBase):
    """
    List Operations 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.query = ""
        self.operations = "nth"
        self.n = 0
        self.strict = False
        self.sort_method = "asc"
        # 按哪些字典字段排序，使用逗号分隔（主排序键、次排序键……）。
        # 为空时回退到旧的 full-hashable-key 行为
        # （等价于按字典递归可哈希后的默认顺序比较）。
        # 这里与 `internal/agent/component/list_operations.go`
        # 里的 `parseSortByFieldList + opSort.SortBy` 路径保持一致。
        self.sort_by = ""
        self.filter = {"operator": "=", "value": ""}
        self.outputs = {"result": {"value": [], "type": "Array of ?"}, "first": {"value": "", "type": "?"}, "last": {"value": "", "type": "?"}}

    @staticmethod
    def _normalize_operation_name(operation):
        """归一化内部输入数据。"""
        op = "" if operation is None else str(operation).strip()
        if op.lower() == "topn":
            return "head"
        return op or "nth"

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_empty(self.query, "query")
        self.operations = self._normalize_operation_name(self.operations)
        self.check_valid_value(
            self.operations,
            "Support operations",
            ["nth", "head", "tail", "filter", "sort", "drop_duplicates"],
        )

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {}


class ListOperations(ComponentBase, ABC):
    """实现 `ListOperations` 相关功能。"""
    component_name = "ListOperations"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        self.input_objects = []
        inputs = getattr(self._param, "query", None)
        self.inputs = self._canvas.get_variable_value(inputs)
        if not isinstance(self.inputs, list):
            raise TypeError("The input of List Operations should be an array.")
        self.set_input_value(inputs, self.inputs)
        if self._param.operations == "nth":
            self._nth()
        elif self._param.operations == "head":
            self._head()
        elif self._param.operations == "tail":
            self._tail()
        elif self._param.operations == "filter":
            self._filter()
        elif self._param.operations == "sort":
            self._sort()
        elif self._param.operations == "drop_duplicates":
            self._drop_duplicates()

    def _coerce_n(self):
        """处理 `_coerce_n` 相关逻辑。"""
        try:
            return int(getattr(self._param, "n", 0))
        except Exception:
            return 0

    def _is_strict(self):
        """判断`strict`。"""
        strict = getattr(self._param, "strict", False)
        if isinstance(strict, str):
            return strict.strip().lower() in {"1", "true", "yes", "on"}
        return bool(strict)

    def _set_outputs(self, outputs):
        """设置`outputs`。"""
        self._param.outputs["result"]["value"] = outputs
        self._param.outputs["first"]["value"] = outputs[0] if outputs else None
        self._param.outputs["last"]["value"] = outputs[-1] if outputs else None

    def _raise_strict_range_error(self, operation, n):
        """处理 `_raise_strict_range_error` 相关逻辑。"""
        raise ValueError(f"{operation} requires n to be within the valid range in strict mode, got {n}.")

    def _nth(self):
        """处理 `_nth` 相关逻辑。"""
        n = self._coerce_n()
        strict = self._is_strict()
        if n == 0:
            if strict:
                self._raise_strict_range_error("nth", n)
            outputs = []
        elif n > 0:
            if n <= len(self.inputs):
                outputs = [self.inputs[n - 1]]
            elif strict:
                self._raise_strict_range_error("nth", n)
            else:
                outputs = []
        else:
            if abs(n) <= len(self.inputs):
                outputs = [self.inputs[n]]
            elif strict:
                self._raise_strict_range_error("nth", n)
            else:
                outputs = []
        self._set_outputs(outputs)

    def _head(self):
        """处理 `_head` 相关逻辑。"""
        n = self._coerce_n()
        strict = self._is_strict()
        if strict:
            if 1 <= n <= len(self.inputs):
                outputs = self.inputs[:n]
            else:
                self._raise_strict_range_error("head", n)
        else:
            if n < 1:
                outputs = []
            else:
                outputs = self.inputs[:n]
        self._set_outputs(outputs)

    def _tail(self):
        """处理 `_tail` 相关逻辑。"""
        n = self._coerce_n()
        strict = self._is_strict()
        if strict:
            if 1 <= n <= len(self.inputs):
                outputs = self.inputs[-n:]
            else:
                self._raise_strict_range_error("tail", n)
        else:
            if n < 1:
                outputs = []
            else:
                outputs = self.inputs[-n:]
        self._set_outputs(outputs)

    def _filter(self):
        """处理 `_filter` 相关逻辑。"""
        self._set_outputs([i for i in self.inputs if self._eval(self._norm(i), self._param.filter["operator"], self._param.filter["value"])])

    def _norm(self, v):
        """处理 `_norm` 相关逻辑。"""
        s = "" if v is None else str(v)
        return s

    def _eval(self, v, operator, value):
        """处理 `_eval` 相关逻辑。"""
        if operator == "=":
            return v == value
        elif operator == "≠":
            return v != value
        elif operator == "contains":
            return value in v
        elif operator == "start with":
            return v.startswith(value)
        elif operator == "end with":
            return v.endswith(value)
        else:
            return False

    def _sort(self):
        """处理 `_sort` 相关逻辑。"""
        items = self.inputs or []
        method = getattr(self._param, "sort_method", "asc") or "asc"
        reverse = method == "desc"

        if not items:
            self._set_outputs([])
            return

        first = items[0]

        if isinstance(first, dict):
            sort_by_raw = getattr(self._param, "sort_by", "") or ""
            sort_by = [k.strip() for k in sort_by_raw.split(",") if k.strip()]
            if sort_by:
                outputs = sorted(
                    items,
                    key=lambda x: tuple(x.get(k) for k in sort_by),
                    reverse=reverse,
                )
            else:
                outputs = sorted(
                    items,
                    key=lambda x: self._hashable(x),
                    reverse=reverse,
                )
        else:
            outputs = sorted(items, reverse=reverse)

        self._set_outputs(outputs)

    def _drop_duplicates(self):
        """处理 `_drop_duplicates` 相关逻辑。"""
        seen = set()
        outs = []
        for item in self.inputs:
            k = self._hashable(item)
            if k in seen:
                continue
            seen.add(k)
            outs.append(item)
        self._set_outputs(outs)

    def _hashable(self, x):
        """处理 `_hashable` 相关逻辑。"""
        if isinstance(x, dict):
            return tuple(sorted((k, self._hashable(v)) for k, v in x.items()))
        if isinstance(x, (list, tuple)):
            return tuple(self._hashable(v) for v in x)
        if isinstance(x, set):
            return tuple(sorted(self._hashable(v) for v in x))
        return x

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "ListOperation in progress"
