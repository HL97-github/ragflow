"""
================================================================================
这个文件定义 LLM 工具插件的基础协议，包括工具元数据结构、插件父类，以…
================================================================================

【这个文件是干什么的？】
  - 这个文件定义 LLM 工具插件的基础协议，包括工具元数据结构、插件父类，以及把元数据转换成 OpenAI tool 格式的辅助函数。

【在项目中的角色】
  - 它是插件作者要遵守的“接口说明书”。只要插件按这里的约定实现，插件管理器和上层模型调用流程就能识别它。

【几个初学者需要知道的概念】
  - `TypedDict`：用于给字典补充静态类型信息，帮助读代码和做类型检查。
  - 插件父类：通过统一父类约束插件必须提供哪些方法。
  - 抽象方法：`get_metadata()` 表示子类必须自己实现，否则这个插件不完整。
  - Tool Schema：大模型调用工具时，需要一份参数结构描述，这里会把内部元数据转成兼容格式。

【谁调用它？】
  - 具体插件类会继承这里的 `LLMToolPlugin`；`plugin_manager.py` 会依赖这里的类型；模型工具编排代码会使用转换函数生成工具描述。
================================================================================
"""
from typing import Any, TypedDict
import pluginlib

from .common import PLUGIN_TYPE_LLM_TOOLS


class LLMToolParameter(TypedDict):
    """实现 `LLMToolParameter` 相关功能。"""
    type: str
    description: str
    displayDescription: str
    required: bool


class LLMToolMetadata(TypedDict):
    """实现 `LLMToolMetadata` 相关功能。"""
    name: str
    displayName: str
    description: str
    displayDescription: str
    parameters: dict[str, LLMToolParameter]


@pluginlib.Parent(PLUGIN_TYPE_LLM_TOOLS)
class LLMToolPlugin:
    """实现 `LLMToolPlugin` 相关功能。"""
    @classmethod
    @pluginlib.abstractmethod
    def get_metadata(cls) -> LLMToolMetadata:
        """获取`metadata`。"""
        pass

    def invoke(self, **kwargs) -> str:
        # 子类应实现真正的工具逻辑；基类只负责给出统一接口。
        """处理 `invoke` 相关逻辑。"""
        raise NotImplementedError


def llm_tool_metadata_to_openai_tool(llm_tool_metadata: LLMToolMetadata) -> dict[str, Any]:
    # 把内部插件元数据转换成模型可直接消费的 function tool 定义。
    """处理 `llm_tool_metadata_to_openai_tool` 相关逻辑。"""
    return {
        "type": "function",
        "function": {
            "name": llm_tool_metadata["name"],
            "description": llm_tool_metadata["description"],
            "parameters": {
                "type": "object",
                "properties": {k: {"type": p["type"], "description": p["description"]} for k, p in llm_tool_metadata["parameters"].items()},
                "required": [k for k, p in llm_tool_metadata["parameters"].items() if p["required"]],
            },
        },
    }
