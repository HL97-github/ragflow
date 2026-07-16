"""
================================================================================
定义上传/解析流程中常用的 MIME type 常量与允许的文件类型集合。
================================================================================

【这个文件是干什么的？】
  定义上传/解析流程中常用的 MIME type 常量与允许的文件类型集合。

【在项目中的角色】
  它为文件接入、类型判定和后续解析步骤提供统一的格式白名单。

【几个初学者需要知道的概念】
  - MIME type 是比文件后缀更可靠的格式标识。
  - 系统会按“图片 / 纯文本 / 文档 / CSV”等类型决定是否接收以及如何处理。
  - 这里的常量通常被校验逻辑和文件转换逻辑共享。

【谁调用它？】
  文件上传相关代码、连接器文件过滤逻辑，以及内容解析/转换流程。
================================================================================
"""

PRESENTATION_MIME_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

SPREADSHEET_MIME_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
WORD_PROCESSING_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME_TYPE = "application/pdf"


class UploadMimeTypes:
    IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
    CSV_MIME_TYPES = {"text/csv"}
    TEXT_MIME_TYPES = {
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "text/mdx",
        "text/x-config",
        "text/tab-separated-values",
        "application/json",
        "application/xml",
        "text/xml",
        "application/x-yaml",
    }
    DOCUMENT_MIME_TYPES = {
        PDF_MIME_TYPE,
        WORD_PROCESSING_MIME_TYPE,
        PRESENTATION_MIME_TYPE,
        SPREADSHEET_MIME_TYPE,
        "message/rfc822",
        "application/epub+zip",
    }

    ALLOWED_MIME_TYPES = IMAGE_MIME_TYPES.union(TEXT_MIME_TYPES, DOCUMENT_MIME_TYPES, CSV_MIME_TYPES)
