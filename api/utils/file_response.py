#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
"""
================================================================================
文件响应头工具
================================================================================

【这个文件是干什么的？】
这个模块集中处理文件预览和下载场景下的 HTTP 响应头，
包括推导 `Content-Type`、决定是否强制下载，以及安全地生成文件名。

【在项目中的角色】
它属于 API 工具层，负责把“文件如何返回给浏览器”这类通用细节封装起来，
避免各个接口重复拼接响应头。

【几个初学者需要知道的概念】
1. `Content-Disposition: inline` 表示浏览器可以尝试直接预览。
2. `Content-Disposition: attachment` 表示浏览器应当走下载流程。
3. 某些类型（如 HTML、SVG）为了安全会强制下载，避免浏览器把它们直接渲染。

【谁调用它？】
通常由附件预览接口、文件下载接口、Agent 附件接口等 API 路由调用。
================================================================================
"""

import re
from urllib.parse import urlencode

CONTENT_TYPE_MAP = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "doc": "application/msword",
    "pdf": "application/pdf",
    "csv": "text/csv",
    "xls": "application/vnd.ms-excel",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "txt": "text/plain",
    "py": "text/plain",
    "js": "text/plain",
    "java": "text/plain",
    "c": "text/plain",
    "cpp": "text/plain",
    "h": "text/plain",
    "php": "text/plain",
    "go": "text/plain",
    "ts": "text/plain",
    "sh": "text/plain",
    "cs": "text/plain",
    "kt": "text/plain",
    "sql": "text/plain",
    "md": "text/markdown",
    "markdown": "text/markdown",
    "mdx": "text/markdown",
    "htm": "text/html",
    "html": "text/html",
    "json": "application/json",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "tif": "image/tiff",
    "webp": "image/webp",
    "svg": "image/svg+xml",
    "ico": "image/x-icon",
    "avif": "image/avif",
    "heic": "image/heic",
    "ppt": "application/vnd.ms-powerpoint",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

FORCE_ATTACHMENT_EXTENSIONS = {
    "htm",
    "html",
    "shtml",
    "xht",
    "xhtml",
    "xml",
    "mhtml",
    "svg",
}

FORCE_ATTACHMENT_CONTENT_TYPES = {
    "text/html",
    "image/svg+xml",
    "application/xhtml+xml",
    "text/xml",
    "application/xml",
    "multipart/related",
}


def should_force_attachment(ext: str | None, content_type: str | None = None) -> bool:
    """判断某个文件类型是否应该强制走下载而不是内联预览。"""
    normalized_ext = (ext or "").lower().strip(".")
    if normalized_ext in FORCE_ATTACHMENT_EXTENSIONS:
        return True
    normalized_type = (content_type or "").lower().split(";")[0].strip()
    return normalized_type in FORCE_ATTACHMENT_CONTENT_TYPES


def sanitize_content_disposition_filename(filename: str | None) -> str | None:
    """清洗响应头里的文件名，去掉路径和危险字符。"""
    if not filename:
        return None
    base = re.sub(r"[^\w.\-]", "_", str(filename).split("/")[-1].split("\\")[-1])
    return base or None


def resolve_attachment_content_type(ext: str | None = None, mime_type: str | None = None) -> tuple[str | None, str | None]:
    """根据扩展名或 MIME 类型解析最终的内容类型与标准扩展名。"""
    if mime_type:
        normalized_type = mime_type.lower().split(";")[0].strip()
        for known_ext, known_type in CONTENT_TYPE_MAP.items():
            if known_type == normalized_type:
                return normalized_type, known_ext
        return normalized_type, (ext or "").lower().strip(".") or None
    if ext:
        normalized_ext = ext.lower().strip(".")
        return CONTENT_TYPE_MAP.get(normalized_ext, f"application/{normalized_ext}"), normalized_ext
    return None, None


def apply_preview_file_response_headers(
    response,
    content_type: str | None,
    ext: str | None = None,
    filename: str | None = None,
):
    """为文件预览响应写入合适的响应头。"""
    if content_type:
        response.headers.set("Content-Type", content_type)
    if should_force_attachment(ext, content_type):
        response.headers.set("X-Content-Type-Options", "nosniff")
        response.headers.set("Content-Disposition", "attachment")
        return response
    safe_filename = sanitize_content_disposition_filename(filename)
    if safe_filename:
        response.headers.set("Content-Disposition", f'inline; filename="{safe_filename}"')
    else:
        response.headers.set("Content-Disposition", "inline")
    return response


def apply_download_file_response_headers(
    response,
    content_type: str | None,
    ext: str | None = None,
    filename: str | None = None,
):
    """为文件下载响应写入合适的响应头。"""
    if content_type:
        response.headers.set("Content-Type", content_type)
    if should_force_attachment(ext, content_type):
        response.headers.set("X-Content-Type-Options", "nosniff")
        response.headers.set("Content-Disposition", "attachment")
        return response
    safe_filename = sanitize_content_disposition_filename(filename)
    if safe_filename:
        response.headers.set("Content-Disposition", f'attachment; filename="{safe_filename}"')
    else:
        response.headers.set("Content-Disposition", "attachment")
    return response


def agent_attachment_preview_path(attachment_id: str, *, ext: str | None = None, mime_type: str | None = None) -> str:
    """生成 Agent 附件预览接口路径。"""
    query: dict[str, str] = {}
    if ext:
        query["ext"] = ext
    if mime_type:
        query["mime_type"] = mime_type
    suffix = f"?{urlencode(query)}" if query else ""
    return f"/api/v1/agents/attachments/{attachment_id}/preview{suffix}"
