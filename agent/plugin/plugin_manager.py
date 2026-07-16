"""
================================================================================
这个文件实现插件管理器，负责扫描内置插件目录、加载插件，并按名称保存可用的…
================================================================================

【这个文件是干什么的？】
  - 这个文件实现插件管理器，负责扫描内置插件目录、加载插件，并按名称保存可用的 LLM 工具插件。

【在项目中的角色】
  - 它是插件系统的调度中心。上层代码通常不直接和 `pluginlib` 打交道，而是通过这里统一获取插件实例。

【几个初学者需要知道的概念】
  - 插件加载器：这里使用 `pluginlib.PluginLoader` 扫描目录，把满足约定的插件类注册进来。
  - 元数据：插件除了执行逻辑，还会暴露名字、描述、参数等信息，方便界面展示和模型调用。
  - 注册表：`_llm_tool_plugins` 本质上是一个内存字典，负责把“工具名”映射到“插件对象”。
  - 内置插件目录：当前实现只从 `embedded_plugins` 目录加载仓库内自带插件。

【谁调用它？】
  - `agent.plugin.__init__` 会创建全局插件管理器实例；需要列出工具或按名称取工具的代码会调用这里的方法。
================================================================================
"""
import logging
import os
from pathlib import Path
import pluginlib

from .common import PLUGIN_TYPE_LLM_TOOLS

from .llm_tool_plugin import LLMToolPlugin


class PluginManager:
    """管理 `PluginManager` 相关资源与状态。"""
    _llm_tool_plugins: dict[str, LLMToolPlugin]

    def __init__(self) -> None:
        # 以工具名为键缓存插件，便于后续按名称快速查找。
        """初始化实例并准备运行所需状态。"""
        self._llm_tool_plugins = {}

    def load_plugins(self) -> None:
        # 从当前插件包下的内置插件目录中扫描并加载插件实现。
        """加载`plugins`。"""
        loader = pluginlib.PluginLoader(paths=[str(Path(os.path.dirname(__file__), "embedded_plugins"))])

        for type, plugins in loader.plugins.items():
            for name, plugin in plugins.items():
                logging.info(f"Loaded {type} plugin {name} version {plugin.version}")

                if type == PLUGIN_TYPE_LLM_TOOLS:
                    # 这里使用插件元数据中的 name 作为统一索引键，而不是类名。
                    metadata = plugin.get_metadata()
                    self._llm_tool_plugins[metadata["name"]] = plugin

    def get_llm_tools(self) -> list[LLMToolPlugin]:
        """获取`llm tools`。"""
        return list(self._llm_tool_plugins.values())

    def get_llm_tool_by_name(self, name: str) -> LLMToolPlugin | None:
        """获取`llm tool by name`。"""
        return self._llm_tool_plugins.get(name)

    def get_llm_tools_by_names(self, tool_names: list[str]) -> list[LLMToolPlugin]:
        """获取`llm tools by names`。"""
        results = []

        for name in tool_names:
            plugin = self._llm_tool_plugins.get(name)

            if plugin is not None:
                # 只返回成功命中的插件；不存在的名称会被自然忽略。
                results.append(plugin)

        return results
