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
本模块收集 `test/unit_test/deepdoc/vision/test_operators_standardize_image.py` 的单元测试，围绕 `operators standardize image` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import os
import sys
from types import ModuleType

import pytest


# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 会 绝不能 桩对象
_STUB_MODULE_NAMES = ("rag", "rag.utils", "rag.utils.lazy_image")


@pytest.fixture
def operators_module():
    """执行 `operators 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    snapshot = {name: sys.modules.get(name) for name in _STUB_MODULE_NAMES}

    rag_pkg = sys.modules.setdefault(
        "rag", ModuleType("rag"),
    )
    rag_pkg.__path__ = [os.path.join(project_root, "rag")]

    rag_utils = sys.modules.setdefault(
        "rag.utils", ModuleType("rag.utils"),
    )
    rag_utils.__path__ = [os.path.join(project_root, "rag", "utils")]

    lazy_image = ModuleType("rag.utils.lazy_image")
    lazy_image.ensure_pil_image = lambda im: im
    sys.modules["rag.utils.lazy_image"] = lazy_image

    operators_path = os.path.join(
        project_root, "deepdoc", "vision", "operators.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_test_operators_under_test", operators_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    try:
        yield module
    finally:
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 桩对象
        for name in _STUB_MODULE_NAMES:
            if name in sys.modules and sys.modules[name] is snapshot.get(name):
                continue
            if snapshot[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = snapshot[name]


def test_standardize_image_class_resolves_by_canonical_name(operators_module):
    """验证 `测试 standardize image class resolves by canonical name` 场景的行为与断言结果保持一致。"""
    assert hasattr(operators_module, "StandardizeImage"), (
        "deepdoc.vision.operators must expose a 'StandardizeImage' class — "
        "recognizer.py dispatches preprocessing ops by this name; a typo in "
        "the class name causes AttributeError at runtime."
    )
    assert isinstance(operators_module.StandardizeImage, type), (
        "StandardizeImage must be a class."
    )


def test_standardize_image_callable_matches_legacy_alias_name(operators_module):
    """验证 `测试 standardize image callable matches legacy alias name` 场景的行为与断言结果保持一致。"""
    assert not hasattr(operators_module, "StandardizeImag"), (
        "The misspelled 'StandardizeImag' class name should have been "
        "removed; if something still references it, add a compatibility "
        "shim and revisit this assertion."
    )


def test_standardize_image_normalizes_input_with_mean_std_and_is_scale(operators_module):
    """验证 `测试 standardize image normalizes 输入 with mean std 并且 是 scale` 场景的行为与断言结果保持一致。"""
    import numpy as np

    op = operators_module.StandardizeImage(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5],
        is_scale=True,
        norm_type="mean_std",
    )

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    im = np.array([[[255.0, 255.0, 255.0]]], dtype=np.float32)
    im_info = {}

    out_im, out_info = op(im, im_info)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert out_im.shape == im.shape
    assert np.allclose(out_im, [[[1.0, 1.0, 1.0]]]), (
        f"Expected mean-std normalized output of [[[1,1,1]]], got {out_im!r}"
    )
    # 是 通过
    assert out_info is im_info


def test_standardize_image_skips_scaling_when_is_scale_false(operators_module):
    """验证 `测试 standardize image skips scaling when 是 scale false` 场景的行为与断言结果保持一致。"""
    import numpy as np

    op = operators_module.StandardizeImage(
        mean=[1.0, 1.0, 1.0],
        std=[2.0, 2.0, 2.0],
        is_scale=False,
        norm_type="mean_std",
    )

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    im = np.array([[[9.0, 9.0, 9.0]]], dtype=np.float32)
    out_im, _ = op(im, {})

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert np.allclose(out_im, [[[4.0, 4.0, 4.0]]]), (
        f"Expected is_scale=False path to skip /255, got {out_im!r}"
    )


def test_standardize_image_norm_type_none_passes_image_through(operators_module):
    """验证 `测试 standardize image norm 类型 none passes image 通过` 场景的行为与断言结果保持一致。"""
    import numpy as np

    op = operators_module.StandardizeImage(
        mean=[123.0, 456.0, 789.0],  # 该
        std=[1.0, 1.0, 1.0],
        is_scale=True,
        norm_type="none",
    )

    im = np.array([[[255.0, 255.0, 255.0]]], dtype=np.float32)
    out_im, _ = op(im, {})

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert np.allclose(out_im, [[[1.0, 1.0, 1.0]]]), (
        f"Expected norm_type='none' to skip mean/std, got {out_im!r}"
    )


def test_standardize_image_via_module_getattr_dispatch_path(operators_module):
    """验证 `测试 standardize image 通过 模块 getattr dispatch 路径` 场景的行为与断言结果保持一致。"""
    import numpy as np

    op_info = {
        "is_scale": True,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "type": "StandardizeImage",
    }
    new_op_info = op_info.copy()
    op_type = new_op_info.pop("type")

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 是
    op = getattr(operators_module, op_type)(**new_op_info)

    im = np.array([[[255.0, 255.0, 255.0]]], dtype=np.float32)
    out_im, _ = op(im, {})

    assert np.allclose(out_im, [[[1.0, 1.0, 1.0]]])
