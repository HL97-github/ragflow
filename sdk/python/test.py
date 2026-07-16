"""
功能概述：
    提供一个最简单的交互式智能体对话脚本，便于本地快速验证 SDK 连通性。

主要内容：
    通过 `RAGFlow` 客户端获取指定智能体、创建会话，并以流式方式持续输出回答内容。

使用方式：
    根据实际环境替换 API Key、服务地址和智能体 ID，然后直接运行脚本并在命令行输入问题。

注意事项：
    本脚本包含硬编码示例凭据，仅适合本地演示；生产环境应改用安全的配置注入方式。
"""

from .ragflow_sdk import RAGFlow

rag_object = RAGFlow(api_key="ragflow-FDfRECsXDRagsKPxb_EfZdDPcmngavSgYEzbU_Blgq4", base_url="http://localhost:9222")
assistant = rag_object.get_agent("b0bc46e43dfc11f1b4ff84ba59bc54d9")
session = assistant.create_session()

print("\n==================== Miss R =====================\n")
print("Hello. What can I do for you?")

while True:
    question = input("\n==================== User =====================\n> ")
    print("\n==================== Miss R =====================\n")

    cont = ""
    for ans in session.ask(question, stream=True):
        print(ans.content[len(cont) :], end="", flush=True)
        cont = ans.content
