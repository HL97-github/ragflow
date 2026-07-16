"""
================================================================================
模块名称：Firecrawl 内容处理模块。
================================================================================

【这个文件是干什么的？】
  模块名称：Firecrawl 内容处理模块。
  主要职责：把 Firecrawl 抓取结果清洗、补全元数据，并转换为适合 RAGFlow 使用的文档与分块结构。
  关键组成：模块提供 `RAGFlowDocument` 数据结构，以及 `FirecrawlProcessor` 中的清洗、提取、切块和校验逻辑。
  使用说明：上层通常先拿到 `ScrapedContent`，再调用处理器生成文档；如需进一步做 RAG 切块，可继续调用分块方法。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import re
import hashlib
from typing import List, Dict, Any
from dataclasses import dataclass
import logging
from datetime import datetime

from firecrawl_connector import ScrapedContent


@dataclass
class RAGFlowDocument:
    """表示已经转换为 RAGFlow 格式的文档对象。"""

    id: str
    title: str
    content: str
    source_url: str
    metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime
    content_type: str = "text"
    language: str = "en"
    chunk_size: int = 1000
    chunk_overlap: int = 200


class FirecrawlProcessor:
    """负责把 Firecrawl 抓取内容转换为 RAGFlow 可消费的数据结构。"""

    def __init__(self):
        """初始化处理器并准备日志记录器。"""
        self.logger = logging.getLogger(__name__)

    def generate_document_id(self, url: str, content: str) -> str:
        """根据 URL 与内容片段生成稳定且唯一的文档标识。"""
        # 基于 URL 与部分内容计算哈希，尽量让同一网页内容映射到稳定 ID。
        content_hash = hashlib.md5(f"{url}:{content[:100]}".encode()).hexdigest()
        return f"firecrawl_{content_hash}"

    def clean_content(self, content: str) -> str:
        """清洗文本内容，减少空白、标签和特殊字符带来的干扰。"""
        if not content:
            return ""

        # 先压缩多余空白，避免后续索引时出现大量无意义分隔。
        content = re.sub(r"\s+", " ", content)

        # 如果输入中仍带有 HTML 标签，则直接剥离标签文本。
        content = re.sub(r"<[^>]+>", "", content)

        # 删除可能影响后续处理的特殊字符，保留常见标点与字母数字。
        content = re.sub(r"[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\']", "", content)

        return content.strip()

    def extract_title(self, content: ScrapedContent) -> str:
        """优先从显式字段或 Markdown 标题中提取文档标题。"""
        if content.title:
            return content.title

        if content.metadata and content.metadata.get("title"):
            return content.metadata["title"]

        # 如果没有显式标题，则尝试从 Markdown 一级标题中提取。
        if content.markdown:
            title_match = re.search(r"^#\s+(.+)$", content.markdown, re.MULTILINE)
            if title_match:
                return title_match.group(1).strip()

        # 最后退化为使用 URL 末段，保证标题字段不为空。
        return content.url.split("/")[-1] or content.url

    def extract_description(self, content: ScrapedContent) -> str:
        """提取文档描述信息，必要时从正文首段生成摘要。"""
        if content.description:
            return content.description

        if content.metadata and content.metadata.get("description"):
            return content.metadata["description"]

        # 当没有显式描述时，尝试从 Markdown 首段推导简介。
        if content.markdown:
            # 先移除标题行，再选取第一个非空段落作为摘要来源。
            text = re.sub(r"^#+\s+.*$", "", content.markdown, flags=re.MULTILINE)
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            if paragraphs:
                return paragraphs[0][:200] + "..." if len(paragraphs[0]) > 200 else paragraphs[0]

        return ""

    def extract_language(self, content: ScrapedContent) -> str:
        """从元数据或简单词频规则中推断文档语言。"""
        if content.metadata and content.metadata.get("language"):
            return content.metadata["language"]

        # 这里仅做非常粗粒度的启发式检测，适合无语言标记时的兜底。
        if content.markdown:
            text = content.markdown.lower()
            if any(word in text for word in ["the", "and", "or", "but", "in", "on", "at"]):
                return "en"
            elif any(word in text for word in ["le", "la", "les", "de", "du", "des"]):
                return "fr"
            elif any(word in text for word in ["der", "die", "das", "und", "oder"]):
                return "de"
            elif any(word in text for word in ["el", "la", "los", "las", "de", "del"]):
                return "es"

        return "en"  # 默认使用英语，避免语言字段缺失。

    def create_metadata(self, content: ScrapedContent) -> Dict[str, Any]:
        """为 RAGFlow 文档构造更完整的元数据字典。"""
        metadata = {
            "source": "firecrawl",
            "url": content.url,
            "domain": self.extract_domain(content.url),
            "scraped_at": datetime.utcnow().isoformat(),
            "status_code": content.status_code,
            "content_length": len(content.markdown or ""),
            "has_html": bool(content.html),
            "has_markdown": bool(content.markdown),
        }

        # 如果抓取结果带有原始元数据，则一并保留下来，便于后续检索与展示。
        if content.metadata:
            metadata.update(
                {
                    "original_title": content.metadata.get("title"),
                    "original_description": content.metadata.get("description"),
                    "original_language": content.metadata.get("language"),
                    "original_keywords": content.metadata.get("keywords"),
                    "original_robots": content.metadata.get("robots"),
                    "og_title": content.metadata.get("ogTitle"),
                    "og_description": content.metadata.get("ogDescription"),
                    "og_image": content.metadata.get("ogImage"),
                    "og_url": content.metadata.get("ogUrl"),
                }
            )

        return metadata

    def extract_domain(self, url: str) -> str:
        """从 URL 中解析出域名。"""
        try:
            from urllib.parse import urlparse

            return urlparse(url).netloc
        except Exception:
            return ""

    def process_content(self, content: ScrapedContent) -> RAGFlowDocument:
        """把单条抓取结果转换为标准 RAGFlow 文档。"""
        if content.error:
            raise ValueError(f"Content has error: {content.error}")

        # 优先使用 Markdown，其次回退到 HTML，保证文档正文来源明确。
        primary_content = content.markdown or content.html or ""
        if not primary_content:
            raise ValueError("No content available to process")

        # 对正文做统一清洗，减少后续切块与索引噪声。
        cleaned_content = self.clean_content(primary_content)

        # 补全标题、语言和元数据，形成完整文档描述。
        title = self.extract_title(content)
        language = self.extract_language(content)
        metadata = self.create_metadata(content)

        # 生成稳定文档 ID，便于后续去重或追踪。
        doc_id = self.generate_document_id(content.url, cleaned_content)

        # 构造最终文档对象，供上层入库或继续切块。
        document = RAGFlowDocument(
            id=doc_id,
            title=title,
            content=cleaned_content,
            source_url=content.url,
            metadata=metadata,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
            content_type="text",
            language=language,
        )

        return document

    def process_batch(self, contents: List[ScrapedContent]) -> List[RAGFlowDocument]:
        """批量处理抓取结果，并跳过无法成功转换的条目。"""
        documents = []

        for content in contents:
            try:
                document = self.process_content(content)
                documents.append(document)
            except Exception as e:
                self.logger.error(f"Failed to process content from {content.url}: {e}")
                continue

        return documents

    def chunk_content(self, document: RAGFlowDocument, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
        """按指定大小与重叠长度对文档正文进行切块。"""
        content = document.content
        chunks = []

        if len(content) <= chunk_size:
            return [{"id": f"{document.id}_chunk_0", "content": content, "metadata": {**document.metadata, "chunk_index": 0, "total_chunks": 1}}]

        # 使用滑动窗口切分内容，兼顾块大小与上下文重叠。
        start = 0
        chunk_index = 0

        while start < len(content):
            end = start + chunk_size

            # 如果可能，尽量在句号处截断，减少把一句话硬拆开的概率。
            if end < len(content):
                # 只在当前窗口内回找句末，避免切块边界过早回退。
                sentence_end = content.rfind(".", start, end)
                if sentence_end > start + chunk_size // 2:
                    end = sentence_end + 1

            chunk_content = content[start:end].strip()

            if chunk_content:
                chunks.append(
                    {
                        "id": f"{document.id}_chunk_{chunk_index}",
                        "content": chunk_content,
                        "metadata": {
                            **document.metadata,
                            "chunk_index": chunk_index,
                            "total_chunks": len(chunks) + 1,  # 先写入占位值，循环结束后统一修正。
                            "chunk_start": start,
                            "chunk_end": end,
                        },
                    }
                )
                chunk_index += 1

            # 下一个块从带重叠的位置继续，保留部分上下文。
            start = end - chunk_overlap
            if start >= len(content):
                break

        # 全部切块完成后，再补齐准确的总块数。
        for chunk in chunks:
            chunk["metadata"]["total_chunks"] = len(chunks)

        return chunks

    def validate_document(self, document: RAGFlowDocument) -> bool:
        """校验文档是否满足最基本的 RAGFlow 入库条件。"""
        if not document.id:
            return False

        if not document.title:
            return False

        if not document.content:
            return False

        if not document.source_url:
            return False

        return True
