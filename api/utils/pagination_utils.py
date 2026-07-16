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
================================================================================
分页参数工具
================================================================================

【这个文件是干什么的？】
这个模块提供 REST API 分页参数的通用校验逻辑，
目前主要负责限制 `page_size` 的最大值。

【在项目中的角色】
它是一个非常轻量的 API 工具模块，
把分页边界控制集中起来，避免不同接口各自硬编码上限。

【几个初学者需要知道的概念】
1. `page_size` 表示每页返回多少条数据。
2. 对公开 API 来说，限制最大页大小可以防止单次请求拉取过多数据。
3. 这种工具函数通常不关心业务数据本身，只处理通用输入约束。

【谁调用它？】
通常由带分页能力的 REST API 处理函数调用。
================================================================================
"""

REST_API_MAX_PAGE_SIZE = 100


def validate_rest_api_page_size(page_size: int) -> int:
    """校验 REST API 的 `page_size` 是否超过公开上限。"""
    if page_size > REST_API_MAX_PAGE_SIZE:
        raise ValueError(f"page_size must be less than or equal to {REST_API_MAX_PAGE_SIZE}")
    return page_size
