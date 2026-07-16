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
【这个文件是干什么的？】
把普通 Python 函数声明成可供大模型调用的工具，并生成对应 schema。

=====
【在项目中的角色】
它位于函数工具层，连接 Python 函数签名、docstring 与 OpenAI 风格的 tool schema。

=====
【几个初学者需要知道的概念】
1. 工具调用要求函数元信息能被模型理解。
2. 函数签名、类型注解和 docstring 可以自动生成 schema。
3. 运行工具时还需要维护会话上下文与超时控制。

=====
【谁调用它？】
聊天模型的工具绑定逻辑、代理执行器以及自定义函数工具编写者都会调用它。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Mapping
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

from common.misc_utils import thread_pool_exec


_PY_TO_JSON: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    type(None): "null",
}


def _py_type_to_json(py_type: Any) -> dict[str, Any]:
    """
    做什么：
    - 执行 `_py_type_to_json` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `py_type`：参数 `py_type`，供当前函数内部逻辑使用。 类型提示为 `Any`。

    返回：
    - 返回 `dict[str, Any]` 类型结果，具体内容由实现逻辑决定。
    """
    if py_type is inspect.Parameter.empty or py_type is Any:
        return {"type": "string"}

    origin = get_origin(py_type)
    if origin is Union:
        non_none = [a for a in get_args(py_type) if a is not type(None)]
        if len(non_none) == 1:
            return _py_type_to_json(non_none[0])
        return {"type": "string"}

    if origin in (list, tuple, set, frozenset):
        item_args = get_args(py_type)
        item_schema = _py_type_to_json(item_args[0]) if item_args else {"type": "string"}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        return {"type": "object"}

    if isinstance(py_type, type):
        return {"type": _PY_TO_JSON.get(py_type, "string")}

    return {"type": "string"}


_PARAM_RE = re.compile(r"^\s*:param\s+(?P<name>\w+)\s*:\s*(?P<desc>.*?)\s*$")
_GOOGLE_ARGS_HDR_RE = re.compile(r"^(Args|Arguments|Parameters)\s*:\s*$")
_GOOGLE_SECTION_HDR_RE = re.compile(
    r"^(Returns?|Yields?|Raises|Notes?|Examples?|Attributes?|Todo|See Also|Warning|Warnings|Tip)\s*:\s*$"
)
# Google 风格参数行：前导缩进、参数名、可选的 ``(type)``，
# 后面接 ``: description``；描述可以先留空，再由续行补齐。
_GOOGLE_PARAM_RE = re.compile(
    r"^(?P<indent>\s+)(?P<name>\w+)\s*(?:\([^)]*\))?\s*:\s*(?P<desc>.*)$"
)


def _parse_param_docs(docstring: str | None) -> tuple[str, dict[str, str]]:
    """
    做什么：
    - 解析或提取 `_parse_param_docs` 相关信息。

    关键参数：
    - `docstring`：参数 `docstring`，供当前函数内部逻辑使用。 类型提示为 `str | None`。

    返回：
    - 返回 `tuple[str, dict[str, str]]` 类型结果，具体内容由实现逻辑决定。
    """
    if not docstring:
        return "", {}

    lines = inspect.cleandoc(docstring).splitlines()
    desc_lines: list[str] = []
    param_docs: dict[str, str] = {}
    state = "desc"  # "desc" | "rst_param" | "google_args" | "other_section"
    current_param: str | None = None
    current_indent = 0
    after_first_param = False

    def _append_continuation(name: str, text: str) -> None:
        """
        做什么：
        - 对输入数据执行 `_append_continuation` 对应的整理或转换。

        关键参数：
        - `name`：参数 `name`，供当前函数内部逻辑使用。 类型提示为 `str`。
        - `text`：待处理的文本内容。 类型提示为 `str`。

        返回：
        - 返回 `None` 类型结果，具体内容由实现逻辑决定。
        """
        param_docs[name] = (param_docs[name] + " " + text).strip() if param_docs.get(name) else text

    for line in lines:
        stripped = line.strip()
        line_indent = len(line) - len(line.lstrip())

        # reST 风格的 `:param:` 行可以在任意状态下识别，并会重置当前解析状态。
        m = _PARAM_RE.match(line)
        if m:
            current_param = m.group("name")
            current_indent = line_indent
            param_docs[current_param] = m.group("desc").strip()
            state = "rst_param"
            after_first_param = True
            continue

        # 识别 Google 风格的分节标题。
        if _GOOGLE_ARGS_HDR_RE.match(stripped):
            state = "google_args"
            current_param = None
            after_first_param = True
            continue
        if _GOOGLE_SECTION_HDR_RE.match(stripped):
            state = "other_section"
            current_param = None
            after_first_param = True
            continue

        # 识别 `Args` 段里的 Google 风格参数项。
        if state == "google_args":
            gm = _GOOGLE_PARAM_RE.match(line)
            if gm:
                current_param = gm.group("name")
                current_indent = line_indent
                param_docs[current_param] = gm.group("desc").strip()
                continue

        # 把续行并到最近一个 reST 或 Google 风格参数描述里。
        if state in ("rst_param", "google_args") and current_param and stripped:
            if line_indent > current_indent:
                _append_continuation(current_param, stripped)
                continue

        # 空行会结束当前参数的续写，但不会离开整体解析状态。
        if not stripped:
            current_param = None
            continue

        # 位于参数块之外、且出现在第一个参数或分节之前的文本，
        # 会被累计为函数整体描述。
        if not after_first_param:
            desc_lines.append(line)

    return "\n".join(desc_lines).strip(), param_docs


def _build_openai_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """
    做什么：
    - 构造 `_build_openai_schema` 对应的结果结构。

    关键参数：
    - `fn`：待注册或待包装的函数对象。 类型提示为 `Callable[..., Any]`。

    返回：
    - 返回 `dict[str, Any]` 类型结果，具体内容由实现逻辑决定。
    """
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    description, param_docs = _parse_param_docs(fn.__doc__)

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        schema = _py_type_to_json(hints.get(name, param.annotation))
        if name in param_docs:
            schema["description"] = param_docs[name]
        properties[name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": description or fn.__name__,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# 这个哨兵值用来区分“调用方没有传 timeout”与“调用方显式传了 `None`”。
# `None` 在这里是合法值，表示一直运行不超时。
_TIMEOUT_UNSET: Any = object()


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    timeout: float | int | None = _TIMEOUT_UNSET,
) -> Callable[..., Any]:
    """
    做什么：
    - 执行 `tool` 对应的核心逻辑，并把结果交给后续流程使用。

    关键参数：
    - `fn`：待注册或待包装的函数对象。 类型提示为 `Callable[..., Any] | None`。
    - `timeout`：超时时间配置。 类型提示为 `float | int | None`。

    返回：
    - 返回 `Callable[..., Any]` 类型结果，具体内容由实现逻辑决定。
    """

    def decorate(f: Callable[..., Any]) -> Callable[..., Any]:
        """
        做什么：
        - 执行 `decorate` 对应的核心逻辑，并把结果交给后续流程使用。

        关键参数：
        - `f`：参数 `f`，供当前函数内部逻辑使用。 类型提示为 `Callable[..., Any]`。

        返回：
        - 返回 `Callable[..., Any]` 类型结果，具体内容由实现逻辑决定。
        """
        f.openai_schema = _build_openai_schema(f)  # type: ignore[attr-defined]
        f._is_tool = True  # type: ignore[attr-defined]
        if timeout is not _TIMEOUT_UNSET:
            f._tool_timeout = timeout  # type: ignore[attr-defined]
        return f

    # ``@tool`` (no parens) — ``fn`` is the function being decorated.
    if fn is not None:
        if not callable(fn):
            raise TypeError(
                "@tool used incorrectly. Use `@tool` or `@tool(timeout=N)`; "
                f"got first positional argument of type {type(fn).__name__}."
            )
        return decorate(fn)

    # ``@tool(timeout=N)`` — return the decorator that will receive the function.
    return decorate


def is_tool(obj: Any) -> bool:
    """
    做什么：
    - 判断 `is_tool` 对应的条件是否成立。

    关键参数：
    - `obj`：待判断或待包装的对象。 类型提示为 `Any`。

    返回：
    - 返回 `bool` 类型结果，具体内容由实现逻辑决定。
    """
    return callable(obj) and getattr(obj, "_is_tool", False)


class FunctionToolSession:
    """
    做什么：
    - 对接 `FunctionToolSession` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """

    def __init__(self, tools: list[Callable[..., Any]]):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `tools`：参数 `tools`，供当前函数内部逻辑使用。 类型提示为 `list[Callable[..., Any]]`。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.tools_map: dict[str, Callable[..., Any]] = {}
        for fn in tools:
            if not is_tool(fn):
                raise TypeError(
                    f"{getattr(fn, '__name__', fn)!r} is not a @tool-decorated callable"
                )
            self.tools_map[fn.openai_schema["function"]["name"]] = fn

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """
        做什么：
        - 为 `FunctionToolSession` 适配器执行 `schemas` 对应的具体模型交互逻辑。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回 `list[dict[str, Any]]` 类型结果，具体内容由实现逻辑决定。
        """
        return [fn.openai_schema for fn in self.tools_map.values()]

    def tool_call(self, name: str, arguments: dict[str, Any], timeout: float | int = 300) -> Any:
        """
        做什么：
        - 为 `FunctionToolSession` 适配器执行 `tool_call` 对应的具体模型交互逻辑。

        关键参数：
        - `name`：参数 `name`，供当前函数内部逻辑使用。 类型提示为 `str`。
        - `arguments`：参数 `arguments`，供当前函数内部逻辑使用。 类型提示为 `dict[str, Any]`。
        - `timeout`：超时时间配置。 类型提示为 `float | int`。

        返回：
        - 返回 `Any` 类型结果，具体内容由实现逻辑决定。
        """
        return asyncio.run(self.tool_call_async(name, arguments, request_timeout=timeout))

    async def tool_call_async(self, name: str, arguments: dict[str, Any], request_timeout: float | int = 300) -> Any:
        """
        做什么：
        - 为 `FunctionToolSession` 适配器执行 `tool_call_async` 对应的具体模型交互逻辑。

        关键参数：
        - `name`：参数 `name`，供当前函数内部逻辑使用。 类型提示为 `str`。
        - `arguments`：参数 `arguments`，供当前函数内部逻辑使用。 类型提示为 `dict[str, Any]`。
        - `request_timeout`：参数 `request_timeout`，供当前函数内部逻辑使用。 类型提示为 `float | int`。

        返回：
        - 返回 `Any` 类型结果，具体内容由实现逻辑决定。
        """
        if name not in self.tools_map:
            raise KeyError(f"Tool {name!r} is not registered")
        if not isinstance(arguments, Mapping):
            raise TypeError(
                f"Tool arguments for {name} must be an object, got {type(arguments).__name__}"
            )
        fn = self.tools_map[name]
        logging.info(f"[FunctionTool] invoke name={name} args={str(arguments)[:200]}")
        if asyncio.iscoroutinefunction(fn):
            coro = fn(**arguments)
        else:
            # Sync callables run in the thread pool. asyncio.wait_for cancels
            # the awaiting task on timeout, but Python cannot interrupt the
            # underlying worker thread — the function keeps running in the
            # background until it returns. Callers should treat sync tools
            # that block on I/O accordingly.
            coro = thread_pool_exec(fn, **arguments)
        # Per-tool timeout set via ``@tool(timeout=N)`` overrides the
        # session-default. ``None`` is a legal explicit choice meaning
        # "wait forever" — ``asyncio.wait_for(..., timeout=None)`` handles it.
        configured = getattr(fn, "_tool_timeout", _TIMEOUT_UNSET)
        effective_timeout = request_timeout if configured is _TIMEOUT_UNSET else configured
        return await asyncio.wait_for(coro, timeout=effective_timeout)