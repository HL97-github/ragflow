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
本模块收集 `test/unit_test/agent/component/test_llm_sys_files.py` 的单元测试，围绕 `llm sys files` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from types import SimpleNamespace

import pytest

from agent.component.llm import LLM

pytestmark = pytest.mark.p1


class _FakeCanvas:
    """提供 `FakeCanvas` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, sys_files=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.globals = {"sys.files": list(sys_files) if sys_files is not None else []}


def _build_component(sys_files=None, sys_prompt="", prompts=None):
    """执行 `构造 component` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    component = LLM.__new__(LLM)
    component._canvas = _FakeCanvas(sys_files=sys_files)
    component._param = SimpleNamespace(
        sys_prompt=sys_prompt,
        prompts=prompts if prompts is not None else [{"role": "user", "content": "{sys.query}"}],
    )
    return component


def test_collect_sys_files_empty_returns_empty():
    """验证 `测试 collect sys files empty 返回 empty` 场景的行为与断言结果保持一致。"""
    component = _build_component(sys_files=[])
    assert component._collect_sys_files() == ([], [])


def test_collect_sys_files_missing_key_returns_empty():
    """验证 `测试 collect sys files missing key 返回 empty` 场景的行为与断言结果保持一致。"""
    component = _build_component()
    component._canvas.globals.pop("sys.files", None)
    assert component._collect_sys_files() == ([], [])


def test_collect_sys_files_text_only():
    """验证 `测试 collect sys files 文本 仅` 场景的行为与断言结果保持一致。"""
    files = ["File: a.pdf\ncontent A", "File: b.txt\ncontent B"]
    component = _build_component(sys_files=files)
    text_parts, image_data_uris = component._collect_sys_files()
    assert text_parts == files
    assert image_data_uris == []


def test_collect_sys_files_images_only():
    """验证 `测试 collect sys files images 仅` 场景的行为与断言结果保持一致。"""
    files = ["data:image/png;base64,AAAA", "data:image/jpeg;base64,BBBB"]
    component = _build_component(sys_files=files)
    text_parts, image_data_uris = component._collect_sys_files()
    assert text_parts == []
    assert image_data_uris == files


def test_collect_sys_files_mixed():
    """验证 `测试 collect sys files mixed` 场景的行为与断言结果保持一致。"""
    files = [
        "File: a.pdf\ncontent A",
        "data:image/png;base64,AAAA",
        "File: b.txt\ncontent B",
    ]
    component = _build_component(sys_files=files)
    text_parts, image_data_uris = component._collect_sys_files()
    assert text_parts == ["File: a.pdf\ncontent A", "File: b.txt\ncontent B"]
    assert image_data_uris == ["data:image/png;base64,AAAA"]


def test_collect_sys_files_skips_non_str_entries():
    """验证 `测试 collect sys files skips non str entries` 场景的行为与断言结果保持一致。"""
    files = ["File: a.pdf\ncontent A", None, 123, {"name": "x"}, "data:image/png;base64,AAAA"]
    component = _build_component(sys_files=files)
    text_parts, image_data_uris = component._collect_sys_files()
    assert text_parts == ["File: a.pdf\ncontent A"]
    assert image_data_uris == ["data:image/png;base64,AAAA"]


def test_collect_sys_files_explicit_in_sys_prompt_skips_injection():
    """验证 `测试 collect sys files explicit 在 sys prompt skips injection` 场景的行为与断言结果保持一致。"""
    files = ["File: a.pdf\ncontent A", "data:image/png;base64,AAAA"]
    component = _build_component(
        sys_files=files,
        sys_prompt="Answer using {sys.files} as context.",
    )
    assert component._collect_sys_files() == ([], [])


def test_collect_sys_files_explicit_in_prompts_entry_skips_injection():
    """验证 `测试 collect sys files explicit 在 prompts entry skips injection` 场景的行为与断言结果保持一致。"""
    files = ["File: a.pdf\ncontent A"]
    component = _build_component(
        sys_files=files,
        prompts=[{"role": "user", "content": "{sys.query}\n\n{sys.files}"}],
    )
    assert component._collect_sys_files() == ([], [])


def test_collect_sys_files_string_prompts_does_not_crash():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 collect sys files 字符串 prompts 会 不 crash` 场景的行为与断言结果保持一致。"""
    files = ["File: a.pdf\ncontent A"]
    component = _build_component(sys_files=files, prompts="some raw template")
    text_parts, image_data_uris = component._collect_sys_files()
    assert text_parts == files
    assert image_data_uris == []
