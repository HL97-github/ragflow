"""
================================================================================
提供 GitHub API 触发限流后的等待辅助函数。
================================================================================

【这个文件是干什么的？】
  提供 GitHub API 触发限流后的等待辅助函数。

【在项目中的角色】
  它把 GitHub 限流恢复时间的计算逻辑集中起来，避免在主 Connector 里散落。

【几个初学者需要知道的概念】
  - GitHub API 有明确的速率限制窗口。
  - SDK 可以读到下一次重置时间，因此等待并不是盲猜。
  - 额外加一分钟是保守做法，用于减少边界时间抖动。

【谁调用它？】
  GitHub Connector 在捕获限流异常后的恢复逻辑。
================================================================================
"""

import time
import logging
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from github import Github


def sleep_after_rate_limit_exception(github_client: Github) -> None:
    """
    睡眠等待，直到 GitHub 的限流窗口重置。

    Args:
        github_client: 触发限流的 GitHub 客户端
    """
    sleep_time = github_client.get_rate_limit().core.reset.replace(tzinfo=timezone.utc) - datetime.now(tz=timezone.utc)
    sleep_time += timedelta(minutes=1)  # 额外多等 1 分钟，降低边界抖动风险
    logging.info("Ran into Github rate-limit. Sleeping %s seconds.", sleep_time.seconds)
    time.sleep(sleep_time.total_seconds())
