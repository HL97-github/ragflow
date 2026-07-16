"""
================================================================================
模块名称：Firecrawl 与 RAGFlow 的核心集成模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 与 RAGFlow 的核心集成模块。
  主要职责：把抓取连接器、内容处理器与界面定义串联起来，形成可直接被 RAGFlow 调用的完整业务入口。
  关键组成：模块包含 `RAGFlowFirecrawlIntegration` 主类，以及创建集成实例的工厂函数 `create_firecrawl_integration`。
  使用说明：宿主系统可先传入配置字典创建集成实例，再调用抓取导入、爬取导入、配置校验和连接测试等方法。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import logging
from typing import List, Dict, Any

from firecrawl_connector import FirecrawlConnector
from firecrawl_config import FirecrawlConfig
from firecrawl_processor import FirecrawlProcessor, RAGFlowDocument
from firecrawl_ui import FirecrawlUIBuilder


class RAGFlowFirecrawlIntegration:
    """封装 Firecrawl 与 RAGFlow 之间主要交互流程的集成类。"""

    def __init__(self, config: FirecrawlConfig):
        """初始化集成对象，并准备连接器、处理器与日志器。"""
        self.config = config
        self.connector = FirecrawlConnector(config)
        self.processor = FirecrawlProcessor()
        self.logger = logging.getLogger(__name__)

    async def scrape_and_import(self, urls: List[str], formats: List[str] = None, extract_options: Dict[str, Any] = None) -> List[RAGFlowDocument]:
        """抓取多个 URL，并把结果转换为 RAGFlow 文档列表。"""
        if formats is None:
            formats = ["markdown", "html"]

        async with self.connector:
            # 先批量抓取网页内容，再统一交给处理器转换。
            scraped_contents = await self.connector.batch_scrape(urls, formats)

            # 把抓取结果整理成 RAGFlow 所需的文档结构。
            documents = self.processor.process_batch(scraped_contents)

            return documents

    async def crawl_and_import(self, start_url: str, limit: int = 100, scrape_options: Dict[str, Any] = None) -> List[RAGFlowDocument]:
        """从起始 URL 开始爬站，并把结果转换为 RAGFlow 文档列表。"""
        if scrape_options is None:
            scrape_options = {"formats": ["markdown", "html"]}

        async with self.connector:
            # 先在 Firecrawl 侧启动爬取任务。
            crawl_job = await self.connector.start_crawl(start_url, limit, scrape_options)

            if crawl_job.error:
                raise Exception(f"Failed to start crawl: {crawl_job.error}")

            # 持续轮询直到爬取任务完成或失败。
            completed_job = await self.connector.wait_for_crawl_completion(crawl_job.job_id)

            if completed_job.error:
                raise Exception(f"Crawl failed: {completed_job.error}")

            # 将爬取结果批量转换为 RAGFlow 文档。
            documents = self.processor.process_batch(completed_job.data or [])

            return documents

    def get_ui_schema(self) -> Dict[str, Any]:
        """返回 Firecrawl 集成所需的完整 UI schema。"""
        return FirecrawlUIBuilder.create_ui_schema()

    def validate_config(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """校验配置字典并返回字段级错误信息。"""
        errors = {}

        # 先校验 API key 是否存在且符合 Firecrawl 的前缀约束。
        api_key = config_dict.get("api_key", "")
        if not api_key:
            errors["api_key"] = "API key is required"
        elif not api_key.startswith("fc-"):
            errors["api_key"] = "API key must start with 'fc-'"

        # 再校验 API 地址是否至少具备基本的 HTTP/HTTPS 前缀。
        api_url = config_dict.get("api_url", "https://api.firecrawl.dev")
        if not api_url.startswith("http"):
            errors["api_url"] = "API URL must start with http:// or https://"

        # 最后校验数值类字段范围，避免请求阶段才暴露低级配置问题。
        try:
            max_retries = int(config_dict.get("max_retries", 3))
            if max_retries < 1 or max_retries > 10:
                errors["max_retries"] = "Max retries must be between 1 and 10"
        except (ValueError, TypeError):
            errors["max_retries"] = "Max retries must be a valid integer"

        try:
            timeout = int(config_dict.get("timeout", 30))
            if timeout < 5 or timeout > 300:
                errors["timeout"] = "Timeout must be between 5 and 300 seconds"
        except (ValueError, TypeError):
            errors["timeout"] = "Timeout must be a valid integer"

        try:
            rate_limit_delay = float(config_dict.get("rate_limit_delay", 1.0))
            if rate_limit_delay < 0.1 or rate_limit_delay > 10.0:
                errors["rate_limit_delay"] = "Rate limit delay must be between 0.1 and 10.0 seconds"
        except (ValueError, TypeError):
            errors["rate_limit_delay"] = "Rate limit delay must be a valid number"

        return errors

    def create_config(self, config_dict: Dict[str, Any]) -> FirecrawlConfig:
        """根据配置字典构造 `FirecrawlConfig` 对象。"""
        return FirecrawlConfig.from_dict(config_dict)

    async def test_connection(self) -> Dict[str, Any]:
        """通过一次简单抓取测试当前配置是否可连通 Firecrawl API。"""
        try:
            async with self.connector:
                # 以简单、稳定的测试地址验证认证信息和请求链路是否可用。
                test_url = "https://httpbin.org/json"
                result = await self.connector.scrape_url(test_url, ["markdown"])

                if result.error:
                    return {"success": False, "error": result.error, "message": "Failed to connect to Firecrawl API"}

                return {
                    "success": True,
                    "message": "Successfully connected to Firecrawl API",
                    "test_url": test_url,
                    "response_time": "N/A",  # 这里预留响应时间字段，未来可再补充真实测量值。
                }

        except Exception as e:
            return {"success": False, "error": str(e), "message": "Connection test failed"}

    def get_supported_formats(self) -> List[str]:
        """返回当前支持的输出格式列表。"""
        return ["markdown", "html", "links", "screenshot"]

    def get_supported_scrape_types(self) -> List[str]:
        """返回当前支持的抓取类型列表。"""
        return ["single", "crawl", "batch"]

    def get_help_text(self) -> Dict[str, str]:
        """返回面向用户的帮助文本。"""
        return FirecrawlUIBuilder.create_help_text()

    def get_validation_rules(self) -> Dict[str, Any]:
        """返回配置校验规则。"""
        return FirecrawlUIBuilder.create_validation_rules()


# 提供一个轻量工厂函数，便于插件层按配置字典直接创建集成对象。
def create_firecrawl_integration(config_dict: Dict[str, Any]) -> RAGFlowFirecrawlIntegration:
    """根据配置字典创建 Firecrawl 集成实例。"""
    config = FirecrawlConfig.from_dict(config_dict)
    return RAGFlowFirecrawlIntegration(config)


# 统一导出集成主类、工厂函数以及常用依赖类型。
__all__ = ["RAGFlowFirecrawlIntegration", "create_firecrawl_integration", "FirecrawlConfig", "FirecrawlConnector", "FirecrawlProcessor", "RAGFlowDocument"]
