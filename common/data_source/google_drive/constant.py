"""
================================================================================
定义 Google Drive 相关的基础 MIME type 常量。
================================================================================

【这个文件是干什么的？】
  定义 Google Drive 相关的基础 MIME type 常量。

【在项目中的角色】
  它为 Drive 文件类型判断、过滤与转换流程提供统一常量来源。

【几个初学者需要知道的概念】
  - Google Drive 会用专门的 MIME type 标识文件夹、快捷方式和普通文件。
  - 这些类型常被用来决定“是否下载”“是否递归”“是否跳过”。
  - 把常量集中定义可以减少魔法字符串散落。

【谁调用它？】
  Google Drive 的文件发现、文档转换和类型判断相关代码。
================================================================================
"""

UNSUPPORTED_FILE_TYPE_CONTENT = ""  # keep empty for now
DRIVE_FOLDER_TYPE = "application/vnd.google-apps.folder"
DRIVE_SHORTCUT_TYPE = "application/vnd.google-apps.shortcut"
DRIVE_FILE_TYPE = "application/vnd.google-apps.file"
