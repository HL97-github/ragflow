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
简历实体词表子包入口模块
================================================================================

【这个文件是干什么的？】
  汇总简历解析过程中使用的学位、地区、行业、学校和公司辅助词表模块。

【在项目中的角色】
  - 位于简历实体子包入口，负责把多个静态词表模块组织到统一命名空间下。
  - 当前文件本身不承载复杂逻辑，主要承担包级说明作用。

【几个初学者需要知道的概念】
  - 实体词表模块通常在导入时就会加载数据文件，启动成本和副作用都需要注意。
  - 真正的查询逻辑分散在具体词表模块中，而不是这个入口文件里。

【谁调用它？】
  - `step_one.py`、`step_two.py` 以及其他简历解析代码会从这里导入实体模块。
  - 外部开发者也可能通过 `deepdoc.parser.resume.entities` 统一访问词表能力。
================================================================================
"""

