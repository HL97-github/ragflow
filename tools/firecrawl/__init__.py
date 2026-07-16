"""
================================================================================
模块名称：Firecrawl 与 RAGFlow 的插件导出模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 与 RAGFlow 的插件导出模块。
  主要职责：集中暴露 Firecrawl 集成所需的核心配置类与连接器，方便外部代码按统一入口导入。
  关键组成：当前模块仅维护版本、作者、描述等元数据，并重导出 `FirecrawlConnector` 与 `FirecrawlConfig`。
  使用说明：当其他模块需要接入 Firecrawl 抓取能力时，优先从本模块导入公开对象，而不是直接依赖底层文件路径。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

__version__ = "1.0.0"
__author__ = "Firecrawl Team"
__description__ = "Firecrawl integration for RAGFlow - Web content scraping and import"

from firecrawl_connector import FirecrawlConnector
from firecrawl_config import FirecrawlConfig

__all__ = ["FirecrawlConnector", "FirecrawlConfig"]
