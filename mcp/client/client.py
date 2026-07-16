#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#


"""
【这个文件是干什么的？】
这个文件提供一个最小化的 MCP SSE 客户端示例，用来连接本地 RAGFlow MCP 服务、初始化会话、列出工具并调用检索工具。
=====
【在项目中的角色】
它属于示例/调试入口，帮助开发者理解 SSE 传输下的 MCP 客户端调用流程，而不是项目内部被大量复用的核心库模块。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. MCP 会话需要先 `initialize()`；2. `sse_client()` 负责建立 SSE 双向流；3. 在 host 模式下通常要通过请求头携带 API Key 或 Bearer Token。
=====
【谁调用它？】
通常由开发者手工运行，或被阅读这个目录的同学当作接入 RAGFlow MCP 服务的参考代码。
"""

from mcp.client.session import ClientSession
from mcp.client.sse import sse_client


async def main():
    """
    演示如何通过 SSE 方式连接 MCP 服务、列出工具并调用一次检索工具。
    """
    try:
        # 如果要以 `host` 模式访问 RAGFlow 服务，就需要在每个请求里附带 `api_key` 作为身份标识。
        # async with sse_client("http://localhost:9382/sse", headers={"api_key": "ragflow-IyMGI1ZDhjMTA2ZTExZjBiYTMyMGQ4Zm"}) as streams:
        # 或者按照 OAuth 2.1 第 5 节的要求，使用 Authorization 请求头。
        # async with sse_client("http://localhost:9382/sse", headers={"Authorization": "Bearer ragflow-IyMGI1ZDhjMTA2ZTExZjBiYTMyMGQ4Zm"}) as streams:

        async with sse_client("http://localhost:9382/sse") as streams:
            async with ClientSession(
                streams[0],
                streams[1],
            ) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(f"{tools.tools=}")
                response = await session.call_tool(name="ragflow_retrieval", arguments={"dataset_ids": ["ce3bb17cf27a11efa69751e139332ced"], "document_ids": [], "question": "How to install neovim?"})
                print(f"Tool response: {response.model_dump()}")

    except Exception as e:
        print(e)


if __name__ == "__main__":
    from anyio import run

    run(main)
