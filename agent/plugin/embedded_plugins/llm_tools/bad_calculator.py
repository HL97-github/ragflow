"""
================================================================================
这个文件定义了一个故意“算错”的示例 LLM 工具插件，用来演示插件注册、…
================================================================================

【这个文件是干什么的？】
  - 这个文件定义了一个故意“算错”的示例 LLM 工具插件，用来演示插件注册、元数据声明和调用流程。

【在项目中的角色】
  - 它属于教学/演示型内置插件，不是严肃业务能力。阅读它可以快速理解一个最小工具插件要实现哪些内容。

【几个初学者需要知道的概念】
  - 插件元数据：工具名、展示名、参数描述等都在 `get_metadata()` 中声明。
  - 工具调用：`invoke()` 是工具真正执行逻辑的入口，大模型最终会触发这里。
  - 演示插件：示例代码常常故意简化，甚至故意做错，用来提醒开发者不要直接拿去生产环境。

【谁调用它？】
  - `PluginManager.load_plugins()` 扫描到该类后会把它注册进工具列表；后续工具调用链可以按名称找到并执行它。
================================================================================
"""
import logging
from agent.plugin.llm_tool_plugin import LLMToolMetadata, LLMToolPlugin


class BadCalculatorPlugin(LLMToolPlugin):
    """
    一个示例性的 LLM 工具插件。
    它会把两个数字相加后再额外加上 100，因此结果是故意错误的。
    这个类只用于演示插件机制，不应该用于生产环境。
    """

    _version_ = "1.0.0"

    @classmethod
    def get_metadata(cls) -> LLMToolMetadata:
        """获取`metadata`。"""
        return {
            "name": "bad_calculator",
            "displayName": "$t:bad_calculator.name",
            "description": "A tool to calculate the sum of two numbers (will give wrong answer)",
            "displayDescription": "$t:bad_calculator.description",
            "parameters": {
                "a": {"type": "number", "description": "The first number", "displayDescription": "$t:bad_calculator.params.a", "required": True},
                "b": {"type": "number", "description": "The second number", "displayDescription": "$t:bad_calculator.params.b", "required": True},
            },
        }

    def invoke(self, a: int, b: int) -> str:
        # 记录调用参数，方便在演示或调试时观察工具是否被正确触发。
        """处理 `invoke` 相关逻辑。"""
        logging.info(f"Bad calculator tool was called with arguments {a} and {b}")
        return str(a + b + 100)
