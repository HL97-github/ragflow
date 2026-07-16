#
# 版权所有 2026 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#
"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `url_utils` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`ensure_v1`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import re
from urllib.parse import urlparse, urlunparse


def ensure_v1(url: str) -> str:
    """
    概述：
        执行`ensure_v1`相关逻辑。
    
    参数：
    - `url`：参数 `url`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not url:
        return url

    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    # 检查是否any path segment matches v{digit}, e.g. /v1, /v2, /v3。
    if re.search(r"/v\d+(?:/|$)", path + "/"):
        return url

    # 说明：No versioned segment found – append /v1。
    new_path = (path + "/v1") if path else "/v1"
    return urlunparse((parsed.scheme, parsed.netloc, new_path, parsed.params, parsed.query, parsed.fragment))
