"""
================================================================================
提供 GitHub Connector 会用到的仓库权限和仓库对象反序列化辅助函数。
================================================================================

【这个文件是干什么的？】
  提供 GitHub Connector 会用到的仓库权限和仓库对象反序列化辅助函数。

【在项目中的角色】
  它把和 PyGithub 对象兼容性相关的细节隔离出来，减少主 Connector 中的噪音。

【几个初学者需要知道的概念】
  - GitHub SDK 的 `Repository` 对象有时需要依赖内部 requester 才能恢复。
  - 持久化缓存时，常需要把复杂 SDK 对象转成可序列化结构。
  - 企业版权限能力在这个仓库里默认没有完整实现。

【谁调用它？】
  GitHub Connector 及其缓存/权限同步相关辅助逻辑。
================================================================================
"""

import logging

from github import Github
from github.Repository import Repository

from common.data_source.models import ExternalAccess

from .models import SerializedRepository


def get_external_access_permission(repo: Repository, github_client: Github) -> ExternalAccess:
    """
    获取仓库的外部访问权限信息。
    这项能力依赖企业版实现。
    """
    # RAGFlow 目前没有实现 Onyx EE 的 external-permissions 体系。
    # 因此这里默认回退为私有/未知权限。
    return ExternalAccess.empty()


def deserialize_repository(cached_repo: SerializedRepository, github_client: Github) -> Repository:
    """
    把 `SerializedRepository` 反序列化回 `Repository` 对象。
    """
    # 尝试取到 requester，不同 PyGithub 版本的私有属性名可能不同。
    try:
        # 通过 `getattr` 获取 requester，避免直接访问私有属性触发静态检查问题。
        requester = getattr(github_client, "_requester", None)
        if requester is None:
            requester = getattr(github_client, "_Github__requester", None)
        if requester is None:
            # 如果拿不到 requester，就只能退回到重新拉取仓库对象。
            raise AttributeError("Could not find requester attribute")

        return cached_repo.to_Repository(requester)
    except Exception as e:
        # 如果上述办法都失败，就直接重新请求仓库。
        logging.warning("Failed to deserialize repository: %s. Attempting to re-fetch.", e)
        repo_id = cached_repo.id
        return github_client.get_repo(repo_id)
