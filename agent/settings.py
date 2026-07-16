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
================================================================================
Agent 运行时参数校验常量
================================================================================

【这个文件是干什么的？】
  集中放 Agent 运行时会反复用到的少量基础常量，主要服务于参数校验和配置解析。

【在项目中的角色】
  - 被 `agent.component.base` 等底层模块引用，避免把“浮点误差容忍值”、
    “参数递归最大层数”写死在实现细节里。

【几个初学者需要知道的概念】
  - 浮点数比较通常不会直接判断是否完全相等，所以会引入一个很小的误差值。
  - Component 参数可能是嵌套对象，递归解析时需要限制最大深度，防止异常配置。

【谁调用它？】
  - `agent.component.base` 中的参数校验和递归更新逻辑。
================================================================================
"""

# 浮点比较容忍的最小误差，避免 0.1 + 0.2 这类精度问题影响判断。
FLOAT_ZERO = 1e-8
# 参数对象允许递归展开的最大层数，避免异常嵌套把解析拖垮。
PARAM_MAXDEPTH = 5
