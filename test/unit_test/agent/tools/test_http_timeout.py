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
模块概述：
本模块收集 `test/unit_test/agent/tools/test_http_timeout.py` 的单元测试，围绕 `HTTP timeout` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import ast
from pathlib import Path

import pytest


def _repo_root() -> Path:
    """执行 `repo root` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Could not locate repo root (no pyproject.toml found)")


TOOLS_DIR = _repo_root() / "agent" / "tools"
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 真实 并且
assert (TOOLS_DIR / "github.py").is_file(), f"agent tools not found at {TOOLS_DIR}"

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 并且 必须 一个
_REQUEST_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
_HTTP_NAMESPACES = {"requests", "httpx"}
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
_HTTP_INSTANCE_NAMES = {"session", "client", "session_client"}


def _root_name(node: ast.AST) -> str | None:
    """执行 `root name` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if isinstance(node, ast.Call):
        node = node.func
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _iter_request_calls(tree: ast.AST):
    """执行 `iter 请求 调用次数` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in _REQUEST_METHODS:
            continue
        root = _root_name(func.value)
        if root in _HTTP_NAMESPACES or root in _HTTP_INSTANCE_NAMES:
            yield node


def _has_timeout(call: ast.Call) -> bool:
    """执行 `has timeout` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if any(kw.arg == "timeout" for kw in call.keywords):
        return True
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    return any(kw.arg is None for kw in call.keywords)


def _tool_files():
    """执行 `tool files` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return sorted(p for p in TOOLS_DIR.glob("*.py") if p.name != "__init__.py")


@pytest.mark.parametrize("path", _tool_files(), ids=lambda p: p.name)
def test_http_calls_have_timeout(path: Path):
    """验证 `测试 HTTP 调用次数 have timeout` 场景的行为与断言结果保持一致。"""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    missing = [f"{path.name}:{call.lineno}" for call in _iter_request_calls(tree) if not _has_timeout(call)]
    assert not missing, "HTTP request(s) without timeout=: " + ", ".join(missing)
