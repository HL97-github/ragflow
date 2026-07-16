#
#  Copyright 2025 The InfiniFlow Authors. 保留所有权利。
#
#  本文件遵循 Apache License 2.0（以下简称“许可证”）。
#  除非遵守该许可证，否则你不得使用本文件。
#  你可以在下列地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，否则本软件
#  按“原样”基础分发，不附带任何保证，
#  无论明示还是默示，均不提供任何形式的担保或条件。
#  关于权限与限制的具体条款，请参见许可证正文。
#  本文件受该许可证约束。
#

"""
【这个文件是干什么的？】
DeepDOC 包入口文件。这里在包导入时开启 beartype 的运行时类型检查，
让 `deepdoc` 包内函数与方法在执行时尽早暴露参数类型问题。
=====
【在项目中的角色】
它不是具体解析器，而是 DeepDOC 这套解析能力的基础开关。
DeepDOC 负责把 PDF、Office、HTML、Markdown、纯文本等文档解析成文本块、表格块或图片块，
供后续 RAG 入库、检索与问答链路复用。
=====
【几个初学者需要知道的概念】
1. 包初始化：导入包时自动执行的模块代码。
2. beartype：一种运行时类型检查工具，用于帮助开发阶段更快发现调用错误。
3. 解析器子模块：真正的 PDF/Word/Excel/HTML 解析逻辑位于 `deepdoc/parser/`。
=====
【谁调用它？】
任何导入 `deepdoc` 或其子模块的代码，都会先间接执行这里的初始化逻辑。
"""

from beartype.claw import beartype_this_package

beartype_this_package()
