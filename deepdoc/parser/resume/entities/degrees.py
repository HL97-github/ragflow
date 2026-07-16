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
学位实体映射模块
================================================================================

【这个文件是干什么的？】
  维护学位编号与名称之间的双向映射，供简历字段标准化与特征抽取复用。

【在项目中的角色】
  - 位于简历实体词表层，负责提供最基础、最稳定的学位字典查询能力。
  - 模块主体是静态映射表，运行期逻辑只有少量编号和名称转换函数。

【几个初学者需要知道的概念】
  - 这里的数据更接近常量协议，很多上游或下游逻辑会直接依赖这些值。
  - 学位名称和编号的双向转换可以避免不同来源简历使用不同枚举体系。

【谁调用它？】
  - `step_one.py`、`step_two.py` 会通过 `get_name()` 和 `get_id()` 使用本模块。
  - 其他需要标准化学历字段的代码也可能直接引用它。
================================================================================
"""

TBL = {
    "94": "EMBA",
    "6": "MBA",
    "95": "MPA",
    "92": "专升本",
    "4": "专科",
    "90": "中专",
    "91": "中技",
    "86": "初中",
    "3": "博士",
    "10": "博士后",
    "1": "本科",
    "2": "硕士",
    "87": "职高",
    "89": "高中",
}

TBL_ = {v: k for k, v in TBL.items()}


def get_name(id):
    """根据学位编号返回标准学位名称。"""
    return TBL.get(str(id), "")


def get_id(nm):
    """根据学位名称返回标准学位编号。"""
    if not nm:
        return ""
    return TBL_.get(nm.upper().strip(), "")
