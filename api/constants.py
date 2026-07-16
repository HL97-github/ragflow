"""
================================================================================
API 层业务常量（到处复用的「魔法数字 / 魔法字符串」集中放这里）
================================================================================

【这个文件是干什么的？】
  把接口层常用的固定值集中定义，避免在各个路由文件里写死 `128`、`"v1"` 等，
  以后要改长度限制或前缀，只改这一处即可。

【在项目中的角色】
  - 被 `api/apps/`、`api/utils/` 等模块 import，做参数校验、拼图片 Data URL、
    标识服务名等。
  - 注意：更底层、跨模块的常量还可能在 `common/constants.py`；本文件偏 API 业务。

【几个初学者需要知道的概念】
  - 常量习惯用全大写命名（NAME_LENGTH_LIMIT），表示「不要随意改这个名字的含义」。
  - `2**10` 是 2 的 10 次方 = 1024。
  - Base64 图片前缀 `data:image/png;base64,` 是前端 `<img src="...">` 直接能显示的格式。

【谁调用它？】
  - 例如文件名长度校验、Memory 功能大小限制、缩略图编码等。
================================================================================
"""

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

# 通用名称最大长度：1024 个字符（2 的 10 次方）
NAME_LENGTH_LIMIT = 2**10

# 把 PNG 二进制变成浏览器可直接显示的 Data URL 时用的前缀
IMG_BASE64_PREFIX = "data:image/png;base64,"

# HTTP API 版本号字符串（路径里常出现 /api/v1/...）
API_VERSION = "v1"
# 本服务在注册/发现场景下使用的名字
RAG_FLOW_SERVICE_NAME = "ragflow"
# 请求等待相关：单次等待约 2 秒，最长可等到 300 秒（例如轮询任务状态）
REQUEST_WAIT_SEC = 2
REQUEST_MAX_WAIT_SEC = 300

# 数据集名称最长 128 字符
DATASET_NAME_LIMIT = 128
# 上传/存储文件名最长 255 字符（常见文件系统限制）
FILE_NAME_LEN_LIMIT = 255
# Memory（记忆）功能：名称最长 128；内容大小上限 10MB（10 * 1024 * 1024 字节）
MEMORY_NAME_LIMIT = 128
NICKNAME_MAX_LENGTH = 100
MEMORY_SIZE_LIMIT = 10 * 1024 * 1024  # Byte
