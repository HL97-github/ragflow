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
本模块收集 `test/unit_test/api/db/services/test_tenant_model_service_split_model_name.py` 的单元测试，围绕 `tenant model 服务 切分 model name` 相关行为组织断言。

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

pytestmark = pytest.mark.p2


def _load_split_model_name():
    """执行 `加载 切分 model name` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    src_path = (
        Path(__file__).resolve().parents[5]
        / "api"
        / "db"
        / "joint_services"
        / "tenant_model_service.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    fn_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "split_model_name"
    )
    module = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {}
    exec(compile(module, str(src_path), "exec"), ns)
    return ns["split_model_name"]


split_model_name = _load_split_model_name()


@pytest.mark.p2
def test_split_model_name_with_at_symbol_in_model_name_lm_studio_embedding():
    """验证 `测试 切分 model name with at symbol 在 model name lm studio Embedding` 场景的行为与断言结果保持一致。"""
    composite = "text-embedding-nomic-embed-text-v1.5@q8_0@lmstudio@LM-Studio"
    pure, instance, provider = split_model_name(composite)

    assert pure == "text-embedding-nomic-embed-text-v1.5@q8_0"
    assert instance == "lmstudio"
    assert provider == "LM-Studio"


@pytest.mark.p2
def test_split_model_name_plain_three_part():
    """验证 `测试 切分 model name plain 三次 part` 场景的行为与断言结果保持一致。"""
    pure, instance, provider = split_model_name("gpt-4o@eastus@OpenAI")

    assert pure == "gpt-4o"
    assert instance == "eastus"
    assert provider == "OpenAI"


@pytest.mark.p2
def test_split_model_name_two_part_defaults_instance():
    """验证 `测试 切分 model name 两个 part defaults instance` 场景的行为与断言结果保持一致。"""
    pure, instance, provider = split_model_name("gpt-4o@OpenAI")

    assert pure == "gpt-4o"
    assert instance == "default"
    assert provider == "OpenAI"


@pytest.mark.p2
def test_split_model_name_bare_model_name():
    """验证 `测试 切分 model name 裸 model name` 场景的行为与断言结果保持一致。"""
    pure, instance, provider = split_model_name("qwen2.5-7b-instruct")

    assert pure == "qwen2.5-7b-instruct"
    assert instance == ""
    assert provider == ""


@pytest.mark.p2
def test_split_model_name_multiple_at_symbols_in_model_name():
    """验证 `测试 切分 model name multiple at symbols 在 model name` 场景的行为与断言结果保持一致。"""
    composite = "foo@bar@baz@q4_k_m@myinst@MyProvider"
    pure, instance, provider = split_model_name(composite)

    assert pure == "foo@bar@baz@q4_k_m"
    assert instance == "myinst"
    assert provider == "MyProvider"


@pytest.mark.p2
def test_split_model_name_three_part_with_at_in_model_name():
    """验证 `测试 切分 model name 三次 part with at 在 model name` 场景的行为与断言结果保持一致。"""
    pure, instance, provider = split_model_name("foo@bar@HuggingFace")

    assert pure == "foo"
    assert instance == "bar"
    assert provider == "HuggingFace"


@pytest.mark.p2
def test_split_model_name_returns_tuple_of_strings():
    """验证 `测试 切分 model name 返回 tuple 的 strings` 场景的行为与断言结果保持一致。"""
    pure, instance, provider = split_model_name("a@b@c")
    assert isinstance(pure, str)
    assert isinstance(instance, str)
    assert isinstance(provider, str)