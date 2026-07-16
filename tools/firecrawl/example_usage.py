"""
================================================================================
模块名称：Firecrawl 集成示例模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 集成示例模块。
  主要职责：演示如何使用 Firecrawl 与 RAGFlow 集成完成单页抓取、站点爬取、批处理、内容切块与配置校验。
  关键组成：模块包含多个异步示例函数，以及统一执行示例流程的 `main` 入口。
  使用说明：开发者可以直接运行本文件观察调用顺序，也可以按需挑选其中的示例函数作为二次开发参考。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import asyncio
import logging

from .ragflow_integration import RAGFlowFirecrawlIntegration, create_firecrawl_integration
from .firecrawl_config import FirecrawlConfig


async def example_single_url_scraping():
    """演示如何抓取单个 URL 并输出转换后的文档信息。"""
    print("=== Single URL Scraping Example ===")

    # 构造最小可用配置，实际使用时需要替换为真实 API key。
    config = {
        "api_key": "fc-your-api-key-here",  # 请替换为你自己的真实 API key。
        "api_url": "https://api.firecrawl.dev",
        "max_retries": 3,
        "timeout": 30,
        "rate_limit_delay": 1.0,
    }

    # 创建集成对象，后续所有示例都通过它访问 Firecrawl。
    integration = create_firecrawl_integration(config)

    # 先测试连接，避免后面抓取时报出更难定位的错误。
    connection_test = await integration.test_connection()
    print(f"Connection test: {connection_test}")

    if not connection_test["success"]:
        print("Connection failed, please check your API key")
        return

    # 抓取单个页面并转换为 RAGFlow 文档。
    urls = ["https://httpbin.org/json"]
    documents = await integration.scrape_and_import(urls)

    for doc in documents:
        print(f"Title: {doc.title}")
        print(f"URL: {doc.source_url}")
        print(f"Content length: {len(doc.content)}")
        print(f"Language: {doc.language}")
        print(f"Metadata: {doc.metadata}")
        print("-" * 50)


async def example_website_crawling():
    """演示如何从起始地址出发爬取整个站点。"""
    print("=== Website Crawling Example ===")

    # 构造基础配置，便于复用到站点爬取示例。
    config = {
        "api_key": "fc-your-api-key-here",  # 请替换为你自己的真实 API key。
        "api_url": "https://api.firecrawl.dev",
        "max_retries": 3,
        "timeout": 30,
        "rate_limit_delay": 1.0,
    }

    # 创建集成对象以执行后续爬取。
    integration = create_firecrawl_integration(config)

    # 从起始站点开始爬取，这里仅抓少量页面用于演示。
    start_url = "https://httpbin.org"
    documents = await integration.crawl_and_import(
        start_url=start_url,
        limit=5,  # 为了演示速度与输出规模，这里最多只抓取 5 个页面。
        scrape_options={"formats": ["markdown", "html"], "extractOptions": {"extractMainContent": True, "excludeTags": ["nav", "footer", "header"]}},
    )

    print(f"Crawled {len(documents)} pages from {start_url}")

    for i, doc in enumerate(documents):
        print(f"Page {i + 1}: {doc.title}")
        print(f"URL: {doc.source_url}")
        print(f"Content length: {len(doc.content)}")
        print("-" * 30)


async def example_batch_processing():
    """演示如何批量抓取多个 URL 并进一步做切块处理。"""
    print("=== Batch Processing Example ===")

    # 批处理示例同样使用一份基础配置。
    config = {
        "api_key": "fc-your-api-key-here",  # 请替换为你自己的真实 API key。
        "api_url": "https://api.firecrawl.dev",
        "max_retries": 3,
        "timeout": 30,
        "rate_limit_delay": 1.0,
    }

    # 创建集成对象以发起批量请求。
    integration = create_firecrawl_integration(config)

    # 一次性抓取多个地址，便于观察批量处理效果。
    urls = ["https://httpbin.org/json", "https://httpbin.org/html", "https://httpbin.org/xml"]

    documents = await integration.scrape_and_import(urls=urls, formats=["markdown", "html"], extract_options={"extractMainContent": True, "excludeTags": ["nav", "footer", "header"]})

    print(f"Processed {len(documents)} URLs")

    for doc in documents:
        print(f"Title: {doc.title}")
        print(f"URL: {doc.source_url}")
        print(f"Content length: {len(doc.content)}")

        # 进一步把文档切成更小的片段，方便后续做 RAG 检索或入库。
        chunks = integration.processor.chunk_content(doc, chunk_size=500, chunk_overlap=100)
        print(f"Number of chunks: {len(chunks)}")
        print("-" * 30)


async def example_content_processing():
    """演示抓取后的内容处理与切块流程。"""
    print("=== Content Processing Example ===")

    # 准备示例所需的基础配置。
    config = {
        "api_key": "fc-your-api-key-here",  # 请替换为你自己的真实 API key。
        "api_url": "https://api.firecrawl.dev",
        "max_retries": 3,
        "timeout": 30,
        "rate_limit_delay": 1.0,
    }

    # 创建集成对象以执行抓取与切块。
    integration = create_firecrawl_integration(config)

    # 抓取页面正文，后续展示切块结果。
    urls = ["https://httpbin.org/html"]
    documents = await integration.scrape_and_import(urls)

    for doc in documents:
        print(f"Original document: {doc.title}")
        print(f"Content length: {len(doc.content)}")

        # 对长文本执行切块，观察每个块的边界与元数据。
        chunks = integration.processor.chunk_content(doc, chunk_size=1000, chunk_overlap=200)

        print(f"Number of chunks: {len(chunks)}")

        for i, chunk in enumerate(chunks):
            print(f"Chunk {i + 1}:")
            print(f"  ID: {chunk['id']}")
            print(f"  Content length: {len(chunk['content'])}")
            print(f"  Metadata: {chunk['metadata']}")
            print()


async def example_error_handling():
    """演示配置错误或接口失败时的异常处理方式。"""
    print("=== Error Handling Example ===")

    # 故意使用非法 API key，观察失败路径是否符合预期。
    config = {"api_key": "invalid-key", "api_url": "https://api.firecrawl.dev", "max_retries": 3, "timeout": 30, "rate_limit_delay": 1.0}

    # 依然按正常流程创建集成对象，错误会在调用阶段暴露。
    integration = create_firecrawl_integration(config)

    # 连接测试预期会失败，用于验证错误提示是否清晰。
    connection_test = await integration.test_connection()
    print(f"Connection test with invalid key: {connection_test}")

    # 再尝试真实抓取，确认异常能够被平滑处理。
    try:
        urls = ["https://httpbin.org/json"]
        documents = await integration.scrape_and_import(urls)
        print(f"Documents scraped: {len(documents)}")
    except Exception as e:
        print(f"Error occurred: {e}")


async def example_configuration_validation():
    """演示如何对不同配置进行合法性校验。"""
    print("=== Configuration Validation Example ===")

    # 准备多组配置，覆盖正常与异常输入。
    test_configs = [
        {"api_key": "fc-valid-key", "api_url": "https://api.firecrawl.dev", "max_retries": 3, "timeout": 30, "rate_limit_delay": 1.0},
        {
            "api_key": "invalid-key",  # 这里故意使用错误格式的 key。
            "api_url": "https://api.firecrawl.dev",
        },
        {
            "api_key": "fc-valid-key",
            "api_url": "invalid-url",  # 这里故意提供不合法的 URL。
            "max_retries": 15,  # 这里故意让重试次数超过允许范围。
            "timeout": 500,  # 这里故意让超时时间超过允许范围。
            "rate_limit_delay": 15.0,  # 这里故意让限流延迟超过允许范围。
        },
    ]

    for i, config in enumerate(test_configs):
        print(f"Test configuration {i + 1}:")
        errors = RAGFlowFirecrawlIntegration(FirecrawlConfig.from_dict(config)).validate_config(config)

        if errors:
            print("  Errors found:")
            for field, error in errors.items():
                print(f"    {field}: {error}")
        else:
            print("  Configuration is valid")
        print()


async def main():
    """顺序执行本模块中的所有示例函数。"""
    # 初始化日志，便于在命令行中观察示例执行过程。
    logging.basicConfig(level=logging.INFO)

    print("Firecrawl RAGFlow Integration Examples")
    print("=" * 50)

    # 依次运行示例，便于按主题观察不同能力。
    await example_configuration_validation()
    await example_single_url_scraping()
    await example_batch_processing()
    await example_content_processing()
    await example_error_handling()

    print("Examples completed!")


if __name__ == "__main__":
    asyncio.run(main())
