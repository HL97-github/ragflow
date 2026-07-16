"""
================================================================================
模块名称：Firecrawl 的 RAGFlow 插件入口模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 的 RAGFlow 插件入口模块。
  主要职责：暴露符合 RAGFlow 集成约定的插件类、配置查询接口、校验入口与连接测试入口。
  关键组成：模块核心是 `FirecrawlRAGFlowPlugin`，并附带多个顶层工厂函数，方便宿主系统按统一方式加载插件。
  使用说明：当 RAGFlow 需要发现或实例化 Firecrawl 插件时，应优先通过本模块提供的公开入口完成对接。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

from typing import Dict, Any
import logging

from ragflow_integration import RAGFlowFirecrawlIntegration, create_firecrawl_integration
from firecrawl_ui import FirecrawlUIBuilder

# 初始化模块级日志记录器，供插件生命周期和异常处理复用。
logger = logging.getLogger(__name__)


class FirecrawlRAGFlowPlugin:
    """提供符合 RAGFlow 约定接口的 Firecrawl 插件封装。"""

    def __init__(self):
        """初始化插件元数据并记录启动日志。"""
        self.name = "firecrawl"
        self.display_name = "Firecrawl Web Scraper"
        self.description = "Import web content using Firecrawl's powerful scraping capabilities"
        self.version = "1.0.0"
        self.author = "Firecrawl Team"
        self.category = "web"
        self.icon = "🌐"

        logger.info(f"Initialized {self.display_name} plugin v{self.version}")

    def get_plugin_info(self) -> Dict[str, Any]:
        """返回供 RAGFlow 展示和识别的插件元信息。"""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "category": self.category,
            "icon": self.icon,
            "supported_formats": ["markdown", "html", "links", "screenshot"],
            "supported_scrape_types": ["single", "crawl", "batch"],
        }

    def get_config_schema(self) -> Dict[str, Any]:
        """返回供 RAGFlow 渲染配置表单的 schema。"""
        return FirecrawlUIBuilder.create_data_source_config()["config_schema"]

    def get_ui_schema(self) -> Dict[str, Any]:
        """返回完整的 Firecrawl UI schema。"""
        return FirecrawlUIBuilder.create_ui_schema()

    def validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """校验配置并返回字段级错误信息。"""
        try:
            integration = create_firecrawl_integration(config)
            return integration.validate_config(config)
        except Exception as e:
            logger.error(f"Configuration validation error: {e}")
            return {"general": str(e)}

    def test_connection(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """测试当前配置能否连通 Firecrawl API。"""
        try:
            integration = create_firecrawl_integration(config)
            # 这里把异步连接测试包装成同步调用，便于插件系统直接使用。
            import asyncio

            return asyncio.run(integration.test_connection())
        except Exception as e:
            logger.error(f"Connection test error: {e}")
            return {"success": False, "error": str(e), "message": "Connection test failed"}

    def create_integration(self, config: Dict[str, Any]) -> RAGFlowFirecrawlIntegration:
        """根据配置创建并返回 Firecrawl 集成实例。"""
        return create_firecrawl_integration(config)

    def get_help_text(self) -> Dict[str, str]:
        """返回面向用户的帮助文本。"""
        return FirecrawlUIBuilder.create_help_text()

    def get_validation_rules(self) -> Dict[str, Any]:
        """返回配置界面使用的校验规则。"""
        return FirecrawlUIBuilder.create_validation_rules()


# 以下函数是给 RAGFlow 插件发现机制使用的统一入口。
def get_plugin() -> FirecrawlRAGFlowPlugin:
    """返回一个 Firecrawl 插件实例。"""
    return FirecrawlRAGFlowPlugin()


def get_integration(config: Dict[str, Any]) -> RAGFlowFirecrawlIntegration:
    """根据给定配置返回 Firecrawl 集成实例。"""
    return create_firecrawl_integration(config)


def get_config_schema() -> Dict[str, Any]:
    """返回插件配置 schema。"""
    return FirecrawlUIBuilder.create_data_source_config()["config_schema"]


def get_ui_schema() -> Dict[str, Any]:
    """返回插件完整 UI schema。"""
    return FirecrawlUIBuilder.create_ui_schema()


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """校验插件配置。"""
    try:
        integration = create_firecrawl_integration(config)
        return integration.validate_config(config)
    except Exception as e:
        return {"general": str(e)}


def test_connection(config: Dict[str, Any]) -> Dict[str, Any]:
    """测试插件配置对应的 Firecrawl API 连通性。"""
    try:
        integration = create_firecrawl_integration(config)
        return integration.test_connection()
    except Exception as e:
        return {"success": False, "error": str(e), "message": "Connection test failed"}


# 统一声明插件对外暴露的主入口与关键类型。
__all__ = [
    "FirecrawlRAGFlowPlugin",
    "get_plugin",
    "get_integration",
    "get_config_schema",
    "get_ui_schema",
    "validate_config",
    "test_connection",
    "RAGFlowFirecrawlIntegration",
    "create_firecrawl_integration",
]
