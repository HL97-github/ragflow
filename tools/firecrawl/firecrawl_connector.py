"""
================================================================================
模块名称：Firecrawl 网络连接模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 网络连接模块。
  主要职责：封装与 Firecrawl HTTP API 的异步通信细节，包括会话管理、重试、限流、抓取与爬取任务查询。
  关键组成：模块定义抓取结果 `ScrapedContent`、爬取任务 `CrawlJob`，以及核心连接器 `FirecrawlConnector`。
  使用说明：上层集成通常通过异步上下文管理器使用连接器，在会话生命周期内执行抓取请求并获取结构化结果。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
from urllib.parse import urlparse

from firecrawl_config import FirecrawlConfig


@dataclass
class ScrapedContent:
    """表示一次 Firecrawl 抓取后返回的内容与相关元数据。"""

    url: str
    markdown: Optional[str] = None
    html: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    title: Optional[str] = None
    description: Optional[str] = None
    status_code: Optional[int] = None
    error: Optional[str] = None


@dataclass
class CrawlJob:
    """表示 Firecrawl 网站爬取任务的状态与结果。"""

    job_id: str
    status: str
    total: Optional[int] = None
    completed: Optional[int] = None
    data: Optional[List[ScrapedContent]] = None
    error: Optional[str] = None


class FirecrawlConnector:
    """负责与 Firecrawl API 进行异步交互的连接器。"""

    def __init__(self, config: FirecrawlConfig):
        """使用给定配置初始化连接器、日志器与限流信号量。"""
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.session: Optional[aiohttp.ClientSession] = None
        self._rate_limit_semaphore = asyncio.Semaphore(config.max_concurrent_requests)

    async def __aenter__(self):
        """进入异步上下文时创建底层 HTTP 会话。"""
        await self._create_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """退出异步上下文时关闭底层 HTTP 会话。"""
        await self._close_session()

    async def _create_session(self):
        """创建带认证头、超时参数与用户代理的 `aiohttp` 会话。"""
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json", "User-Agent": "RAGFlow-Firecrawl-Plugin/1.0.0"}

        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        self.session = aiohttp.ClientSession(headers=headers, timeout=timeout)

    async def _close_session(self):
        """关闭已经创建的 `aiohttp` 会话。"""
        if self.session:
            await self.session.close()

    async def _make_request(self, method: str, endpoint: str, **kwargs) -> Dict[str, Any]:
        """执行带限流与重试策略的 HTTP 请求。"""
        async with self._rate_limit_semaphore:
            # 在发起请求前主动等待，避免超过远端接口的调用频率限制。
            await asyncio.sleep(self.config.rate_limit_delay)

            url = f"{self.config.api_url}{endpoint}"

            for attempt in range(self.config.max_retries):
                try:
                    async with self.session.request(method, url, **kwargs) as response:
                        if response.status == 429:  # 命中限流时按指数退避等待后重试。
                            wait_time = 2**attempt
                            self.logger.warning(f"Rate limited, waiting {wait_time}s")
                            await asyncio.sleep(wait_time)
                            continue

                        response.raise_for_status()
                        return await response.json()

                except aiohttp.ClientError as e:
                    self.logger.error(f"Request failed (attempt {attempt + 1}): {e}")
                    if attempt == self.config.max_retries - 1:
                        raise
                    await asyncio.sleep(2**attempt)

            raise Exception("Max retries exceeded")

    async def scrape_url(self, url: str, formats: List[str] = None, extract_options: Dict[str, Any] = None) -> ScrapedContent:
        """抓取单个 URL，并返回结构化抓取结果。"""
        if formats is None:
            formats = ["markdown", "html"]

        payload = {"url": url, "formats": formats}

        if extract_options:
            payload["extractOptions"] = extract_options

        try:
            response = await self._make_request("POST", "/v2/scrape", json=payload)

            if not response.get("success"):
                return ScrapedContent(url=url, error=response.get("error", "Unknown error"))

            data = response.get("data", {})
            metadata = data.get("metadata", {})

            return ScrapedContent(
                url=url,
                markdown=data.get("markdown"),
                html=data.get("html"),
                metadata=metadata,
                title=metadata.get("title"),
                description=metadata.get("description"),
                status_code=metadata.get("statusCode"),
            )

        except Exception as e:
            self.logger.error(f"Failed to scrape {url}: {e}")
            return ScrapedContent(url=url, error=str(e))

    async def start_crawl(self, url: str, limit: int = 100, scrape_options: Dict[str, Any] = None) -> CrawlJob:
        """启动一个网站爬取任务并返回任务初始状态。"""
        if scrape_options is None:
            scrape_options = {"formats": ["markdown", "html"]}

        payload = {"url": url, "limit": limit, "scrapeOptions": scrape_options}

        try:
            response = await self._make_request("POST", "/v2/crawl", json=payload)

            if not response.get("success"):
                return CrawlJob(job_id="", status="failed", error=response.get("error", "Unknown error"))

            job_id = response.get("id")
            return CrawlJob(job_id=job_id, status="started")

        except Exception as e:
            self.logger.error(f"Failed to start crawl for {url}: {e}")
            return CrawlJob(job_id="", status="failed", error=str(e))

    async def get_crawl_status(self, job_id: str) -> CrawlJob:
        """查询指定爬取任务的当前状态与已返回数据。"""
        try:
            response = await self._make_request("GET", f"/v2/crawl/{job_id}")

            if not response.get("success"):
                return CrawlJob(job_id=job_id, status="failed", error=response.get("error", "Unknown error"))

            status = response.get("status", "unknown")
            total = response.get("total")
            data = response.get("data", [])

            # 将接口返回的原始数据转换为 `ScrapedContent` 对象，便于上层统一处理。
            scraped_content = []
            for item in data:
                metadata = item.get("metadata", {})
                scraped_content.append(
                    ScrapedContent(
                        url=metadata.get("sourceURL", ""),
                        markdown=item.get("markdown"),
                        html=item.get("html"),
                        metadata=metadata,
                        title=metadata.get("title"),
                        description=metadata.get("description"),
                        status_code=metadata.get("statusCode"),
                    )
                )

            return CrawlJob(job_id=job_id, status=status, total=total, completed=len(scraped_content), data=scraped_content)

        except Exception as e:
            self.logger.error(f"Failed to get crawl status for {job_id}: {e}")
            return CrawlJob(job_id=job_id, status="failed", error=str(e))

    async def wait_for_crawl_completion(self, job_id: str, poll_interval: int = 30) -> CrawlJob:
        """轮询指定爬取任务，直到任务结束后返回最终状态。"""
        while True:
            job = await self.get_crawl_status(job_id)

            if job.status in ["completed", "failed", "cancelled"]:
                return job

            self.logger.info(f"Crawl {job_id} status: {job.status}")
            await asyncio.sleep(poll_interval)

    async def batch_scrape(self, urls: List[str], formats: List[str] = None) -> List[ScrapedContent]:
        """并发抓取多个 URL，并汇总每个地址的抓取结果。"""
        if formats is None:
            formats = ["markdown", "html"]

        tasks = [self.scrape_url(url, formats) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 将并发任务中的异常转换为错误结果对象，避免单个失败中断整个批处理。
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(ScrapedContent(url=urls[i], error=str(result)))
            else:
                processed_results.append(result)

        return processed_results

    def validate_url(self, url: str) -> bool:
        """校验 URL 是否具备基本的协议与域名结构。"""
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def extract_domain(self, url: str) -> str:
        """从 URL 中提取域名部分。"""
        try:
            return urlparse(url).netloc
        except Exception:
            return ""
