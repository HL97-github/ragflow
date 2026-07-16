#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
Base64 图片相关工具（占位文件）
================================================================================

【这个文件是干什么的？】
  从文件名可以看出，它打算放「图片 ↔ Base64」相关辅助函数。
  当前文件体内没有实现代码（只有版权头）。

【在项目中的角色】
  - 实际常用的图片 Data URL 前缀定义在 `api/constants.py` 的 ``IMG_BASE64_PREFIX``。
  - 缩略图生成与 Base64 拼接在 `api/utils/file_utils.py` 的 ``thumbnail()``。

【几个初学者需要知道的概念】
  - 若你搜索「如何把图片变 Base64」，优先看 constants + file_utils，而不是本空文件。
  - 需要扩展图片工具时，可以在本文件落地函数，再被业务 import。

【谁调用它？】
  - 目前一般没有业务依赖；保留文件以免破坏包结构或历史引用预期。
================================================================================
"""
