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
模块概述：
本模块收集 `test/unit_test/rag/llm/test_gen_conf_no_mutable_default.py` 的单元测试，围绕 `gen conf 没有 mutable 默认` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import ast
from pathlib import Path
from typing import Union

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
TARGET_FILES = [
    REPO_ROOT / "rag" / "llm" / "chat_model.py",
    REPO_ROOT / "rag" / "llm" / "cv_model.py",
]


def _iter_param_defaults(func: Union[ast.FunctionDef, ast.AsyncFunctionDef]):
    """执行 `iter param defaults` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    args = func.args
    pos_args = args.args
    pos_defaults = args.defaults
    # 会
    for arg, default in zip(pos_args[-len(pos_defaults) :], pos_defaults):
        yield arg.arg, default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            yield arg.arg, default


def _find_mutable_gen_conf_defaults(path: Path):
    """执行 `find mutable gen conf defaults` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for name, default in _iter_param_defaults(node):
            if name != "gen_conf":
                continue
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            if isinstance(default, (ast.Dict, ast.List)) and not getattr(default, "keys", None) and not getattr(default, "elts", None):
                bad.append((node.name, default.lineno))
    return bad


@pytest.mark.parametrize("path", TARGET_FILES, ids=lambda p: p.name)
def test_no_mutable_default_for_gen_conf(path: Path):
    """验证 `测试 没有 mutable 默认 用于 gen conf` 场景的行为与断言结果保持一致。"""
    bad = _find_mutable_gen_conf_defaults(path)
    assert not bad, f"{path.name} has functions declaring `gen_conf` with a mutable default: {bad}. Use `gen_conf=None` and copy with `gen_conf = dict(gen_conf or {{}})` at the top of the function."


def test_target_files_exist():
    """验证 `测试 target files exist` 场景的行为与断言结果保持一致。"""
    for path in TARGET_FILES:
        assert path.is_file(), f"Expected target file at {path}"
