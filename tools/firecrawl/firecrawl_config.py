"""
================================================================================
模块名称：Firecrawl 集成配置模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 集成配置模块。
  主要职责：定义 Firecrawl 接入 RAGFlow 时需要使用的配置结构，并负责基础合法性校验与序列化转换。
  关键组成：模块包含 `FirecrawlConfig` 数据类，以及从环境变量、字典、JSON 字符串互转的辅助方法。
  使用说明：调用方可先构造 `FirecrawlConfig`，再将其传给连接器或集成层，以保证后续请求具备完整配置。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import os
from typing import Dict, Any
from dataclasses import dataclass
import json


@dataclass
class FirecrawlConfig:
    """保存 Firecrawl 集成配置并在初始化后执行基础校验。"""

    api_key: str
    api_url: str = "https://api.firecrawl.dev"
    max_retries: int = 3
    timeout: int = 30
    rate_limit_delay: float = 1.0
    max_concurrent_requests: int = 5

    def __post_init__(self):
        """在数据类初始化完成后校验关键配置项是否合法。"""
        if not self.api_key:
            raise ValueError("Firecrawl API key is required")

        if not self.api_key.startswith("fc-"):
            raise ValueError("Invalid Firecrawl API key format. Must start with 'fc-'")

        if self.max_retries < 1 or self.max_retries > 10:
            raise ValueError("Max retries must be between 1 and 10")

        if self.timeout < 5 or self.timeout > 300:
            raise ValueError("Timeout must be between 5 and 300 seconds")

        if self.rate_limit_delay < 0.1 or self.rate_limit_delay > 10.0:
            raise ValueError("Rate limit delay must be between 0.1 and 10.0 seconds")

    @classmethod
    def from_env(cls) -> "FirecrawlConfig":
        """从环境变量读取配置并构造 `FirecrawlConfig` 实例。"""
        api_key = os.getenv("FIRECRAWL_API_KEY")
        if not api_key:
            raise ValueError("FIRECRAWL_API_KEY environment variable not set")

        return cls(
            api_key=api_key,
            api_url=os.getenv("FIRECRAWL_API_URL", "https://api.firecrawl.dev"),
            max_retries=int(os.getenv("FIRECRAWL_MAX_RETRIES", "3")),
            timeout=int(os.getenv("FIRECRAWL_TIMEOUT", "30")),
            rate_limit_delay=float(os.getenv("FIRECRAWL_RATE_LIMIT_DELAY", "1.0")),
            max_concurrent_requests=int(os.getenv("FIRECRAWL_MAX_CONCURRENT", "5")),
        )

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "FirecrawlConfig":
        """根据字典内容创建配置对象。"""
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """将当前配置对象转换为字典。"""
        return {
            "api_key": self.api_key,
            "api_url": self.api_url,
            "max_retries": self.max_retries,
            "timeout": self.timeout,
            "rate_limit_delay": self.rate_limit_delay,
            "max_concurrent_requests": self.max_concurrent_requests,
        }

    def to_json(self) -> str:
        """将当前配置对象序列化为 JSON 字符串。"""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "FirecrawlConfig":
        """从 JSON 字符串反序列化并创建配置对象。"""
        config_dict = json.loads(json_str)
        return cls.from_dict(config_dict)
