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
本模块收集 `test/unit_test/common/test_file_utils.py` 的单元测试，围绕 `文件 utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import os
import pytest
from unittest.mock import patch
from common import file_utils
from common.file_utils import get_project_base_directory


class TestGetProjectBaseDirectory:
    """归类 `TestGetProjectBaseDirectory` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_project_base_when_no_args(self):
        """验证 `测试 返回 project base when 没有 args` 场景的行为与断言结果保持一致。"""
        result = get_project_base_directory()

        assert result is not None
        assert isinstance(result, str)
        assert os.path.isabs(result)  # Should 返回 路径

    def test_returns_path_with_single_argument(self):
        """验证 `测试 返回 路径 with 单个 argument` 场景的行为与断言结果保持一致。"""
        result = get_project_base_directory("subfolder")

        assert result is not None
        assert "subfolder" in result
        assert result.endswith("subfolder")

    def test_returns_path_with_multiple_arguments(self):
        """验证 `测试 返回 路径 with multiple arguments` 场景的行为与断言结果保持一致。"""
        result = get_project_base_directory("folder1", "folder2", "file.txt")

        assert result is not None
        assert "folder1" in result
        assert "folder2" in result
        assert "file.txt" in result
        assert os.path.basename(result) == "file.txt"

    def test_uses_environment_variable_when_available(self):
        """验证 `测试 使用 environment variable when available` 场景的行为与断言结果保持一致。"""
        test_path = "/custom/project/path"
        with patch.dict(os.environ, {"RAG_PROJECT_BASE": test_path}, clear=False):
            result = get_project_base_directory()
        assert result == test_path

    def test_calculates_default_path_when_no_env_vars(self):
        """验证 `测试 calculates 默认 路径 when 没有 env vars` 场景的行为与断言结果保持一致。"""
        with patch.dict(os.environ, {}, clear=True):  # Clear 全部
            original_base = file_utils.PROJECT_BASE
            try:
                file_utils.PROJECT_BASE = None
                result = get_project_base_directory()

                # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                assert result is not None
                assert os.path.isabs(result)
                assert os.path.basename(result) != ""  # Should 不
            finally:
                file_utils.PROJECT_BASE = original_base

    def test_caches_project_base_value(self):
        """验证 `测试 caches project base 值` 场景的行为与断言结果保持一致。"""
        # 重置 全局

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        first_result = get_project_base_directory()

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        cached_value = file_utils.PROJECT_BASE

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        second_result = get_project_base_directory()

        assert first_result == second_result
        assert file_utils.PROJECT_BASE == cached_value

    def test_path_components_joined_correctly(self):
        """验证 `测试 路径 components joined 正确地` 场景的行为与断言结果保持一致。"""
        base_path = get_project_base_directory()
        expected_path = os.path.join(base_path, "data", "files", "document.txt")

        result = get_project_base_directory("data", "files", "document.txt")

        assert result == expected_path

    def test_handles_empty_string_arguments(self):
        """验证 `测试 handles empty 字符串 arguments` 场景的行为与断言结果保持一致。"""
        result = get_project_base_directory("")

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert result is not None
        assert os.path.isabs(result)


# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
@pytest.mark.parametrize(
    "path_args,expected_suffix",
    [
        ((), ""),  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        (("src",), "src"),
        (("data", "models"), os.path.join("data", "models")),
        (("config", "app", "settings.json"), os.path.join("config", "app", "settings.json")),
    ],
)
def test_various_path_combinations(path_args, expected_suffix):
    """验证 `测试 various 路径 combinations` 场景的行为与断言结果保持一致。"""
    base_path = get_project_base_directory()
    result = get_project_base_directory(*path_args)

    if expected_suffix:
        assert result.endswith(expected_suffix)
    else:
        assert result == base_path
