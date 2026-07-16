"""
【这个文件是干什么的？】
从磁盘加载 Markdown 提示词模板并做缓存。

=====
【在项目中的角色】
它是提示词模板层的基础设施，给上层生成器提供稳定的模板读取入口。

=====
【几个初学者需要知道的概念】
1. 模板文件通常与代码分离，便于独立修改文案。
2. 缓存可以避免重复读盘。
3. 提示词模板命名约定会影响上层加载方式。

=====
【谁调用它？】
`rag.prompts.generator` 以及其他需要按名称读取 prompt 模板的模块。
"""

import os

PROMPT_DIR = os.path.dirname(__file__)

_loaded_prompts = {}


def load_prompt(name: str) -> str:
    """
    做什么：
    - 获取 `load_prompt` 相关的数据、配置或中间结果。

    关键参数：
    - `name`：参数 `name`，供当前函数内部逻辑使用。 类型提示为 `str`。

    返回：
    - 返回 `str` 类型结果，具体内容由实现逻辑决定。
    """
    if name in _loaded_prompts:
        return _loaded_prompts[name]

    path = os.path.join(PROMPT_DIR, f"{name}.md")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prompt file '{name}.md' not found in prompts/ directory.")

    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
        _loaded_prompts[name] = content
        return content
