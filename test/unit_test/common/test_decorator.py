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
本模块收集 `test/unit_test/common/test_decorator.py` 的单元测试，围绕 `decorator` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from common.decorator import singleton


# 测试 用于
@singleton
class TestClass:
    """归类 `TestClass` 相关的测试场景，便于集中阅读断言意图。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.counter = 0

    def increment(self):
        """执行 `increment` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.counter += 1
        return self.counter


# 中文学习注释：说明当前测试场景或辅助步骤的目的。
class TestSingleton:
    """归类 `TestSingleton` 相关的测试场景，便于集中阅读断言意图。"""
    def test_state_persistence(self):
        """验证 `测试 state persistence` 场景的行为与断言结果保持一致。"""
        instance1 = TestClass()
        instance1.increment()
        instance1.increment()

        instance2 = TestClass()
        assert instance2.counter == 2  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_multiple_calls_consistency(self):
        """验证 `测试 multiple 调用次数 consistency` 场景的行为与断言结果保持一致。"""
        instances = [TestClass() for _ in range(5)]

        # 全部 到 相同 对象
        first_instance = instances[0]
        for instance in instances:
            assert instance is first_instance

    def test_instance_methods_work(self):
        """验证 `测试 instance methods 工作` 场景的行为与断言结果保持一致。"""
        instance = TestClass()

        # 测试 调用次数
        result1 = instance.increment()
        result2 = instance.increment()

        assert result1 == 3
        assert result2 == 4
        assert instance.counter == 4


# 中文学习注释：说明当前测试场景或辅助步骤的目的。
def test_singleton_decorator_returns_callable():
    """验证 `测试 singleton decorator 返回 callable` 场景的行为与断言结果保持一致。"""

    class PlainClass:
        """定义 `PlainClass` 相关的测试辅助类型，服务当前单元测试。"""
        pass

    decorated_class = singleton(PlainClass)

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert callable(decorated_class)

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    instance = decorated_class()
    assert isinstance(instance, PlainClass)
