"""
================================================================================
定义 GitHub Connector 用于缓存仓库信息的轻量数据模型。
================================================================================

【这个文件是干什么的？】
  定义 GitHub Connector 用于缓存仓库信息的轻量数据模型。

【在项目中的角色】
  它充当 PyGithub `Repository` 对象的可序列化中间表示，方便暂存和恢复。

【几个初学者需要知道的概念】
  - SDK 对象通常不能直接安全地持久化。
  - 恢复对象时需要 requester、headers 和原始响应数据。
  - 这种“序列化模型”常用于缓存层而不是业务主流程。

【谁调用它？】
  GitHub Connector 与 `github/utils.py` 中的反序列化逻辑。
================================================================================
"""

from typing import Any

from github import Repository
from github.Requester import Requester
from pydantic import BaseModel


class SerializedRepository(BaseModel):
    # id is part of the raw_data as well, just pulled out for convenience
    id: int
    headers: dict[str, str | int]
    raw_data: dict[str, Any]

    def to_Repository(self, requester: Requester) -> Repository.Repository:
        return Repository.Repository(requester, self.headers, self.raw_data, completed=True)
