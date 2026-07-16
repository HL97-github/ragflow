"""
【这个文件是干什么的？】
作为提示词子包入口，承接模板与提示词生成器的命名空间。

=====
【在项目中的角色】
它让提示词相关模块以统一包路径对外暴露，保持 RAG 提示工程层结构清晰。

=====
【几个初学者需要知道的概念】
1. 提示词包通常会区分模板加载与动态拼装两层。
2. 包入口文件应尽量轻量，避免导入时读取过多外部资源。
3. 稳定的导入路径有利于上层复用。

=====
【谁调用它？】
Python 导入系统，以及调用 `rag.prompts.*` 的问答、代理与生成流程。
"""

from . import generator

__all__ = [name for name in dir(generator) if not name.startswith("_")]

globals().update({name: getattr(generator, name) for name in __all__})
