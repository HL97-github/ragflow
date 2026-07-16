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
本模块收集 `test/unit_test/data_source/test_blob_storage_size_threshold_config.py` 的单元测试，围绕 `blob 存储 size threshold config` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
import pytest


_CONFIG_PATH = Path(__file__).parents[3] / "common" / "data_source" / "config.py"


def _load_config_module() -> ModuleType:
    """执行 `加载 config 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    spec = spec_from_file_location("config_under_test", _CONFIG_PATH)
    assert spec is not None
    assert spec.loader is not None

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blob_storage_size_threshold_defaults_to_20_mib_when_environment_variable_is_unset(
    monkeypatch,
):
    """验证 `测试 blob 存储 size threshold defaults 到 20 mib when environment variable 是 unset` 场景的行为与断言结果保持一致。"""
    monkeypatch.delenv("BLOB_STORAGE_SIZE_THRESHOLD", raising=False)

    config_module = _load_config_module()

    assert config_module.BLOB_STORAGE_SIZE_THRESHOLD == 20 * 1024 * 1024


def test_blob_storage_size_threshold_uses_environment_variable_when_set(
    monkeypatch,
):
    """验证 `测试 blob 存储 size threshold 使用 environment variable when set` 场景的行为与断言结果保持一致。"""
    configured_threshold = 50 * 1024 * 1024
    monkeypatch.setenv(
        "BLOB_STORAGE_SIZE_THRESHOLD",
        str(configured_threshold),
    )

    config_module = _load_config_module()

    assert config_module.BLOB_STORAGE_SIZE_THRESHOLD == configured_threshold


def test_blob_storage_size_threshold_raises_clear_error_for_invalid_environment_value(
    monkeypatch,
):
    """验证 `测试 blob 存储 size threshold raises clear 错误 用于 invalid environment 值` 场景的行为与断言结果保持一致。"""
    monkeypatch.setenv("BLOB_STORAGE_SIZE_THRESHOLD", "20MB")

    with pytest.raises(
        ValueError,
        match="BLOB_STORAGE_SIZE_THRESHOLD must be an integer number of bytes",
    ):
        _load_config_module()
