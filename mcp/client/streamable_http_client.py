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
这个文件提供一个最小化的 MCP Streamable HTTP 客户端示例，用来连接本地 RAGFlow MCP 服务并演示一次完整的工具调用。
=====
【在项目中的角色】
它在项目中承担示例和联调入口的角色，帮助开发者理解新版 streamable-http 传输方式下的会话建立与工具调用。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. `streamablehttp_client()` 会返回读写流；2. `ClientSession` 需要先初始化再列工具或调工具；3. host 模式下同样可能需要认证请求头。
=====
【谁调用它？】
通常由开发者手工运行，或被排查 MCP 连通性问题、学习客户端接入方式的人直接参考。
"""

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def main():
    """
    演示如何通过 Streamable HTTP 方式连接 MCP 服务、列出工具并调用一次检索工具。
    """
    try:
        # 如果要以 `host` 模式访问 RAGFlow 服务，就需要在每个请求里附带 `api_key` 作为身份标识。
        # async with streamablehttp_client("http://localhost:9382/mcp/", headers={"api_key": "ragflow-fixS-TicrohljzFkeLLWIaVhW7XlXPXIUW5solFor6o"}) as (read_stream, write_stream, _):
        # 或者按照 OAuth 2.1 第 5 节的要求，使用 Authorization 请求头。
        # async with streamablehttp_client("http://localhost:9382/mcp/", headers={"Authorization": "Bearer ragflow-fixS-TicrohljzFkeLLWIaVhW7XlXPXIUW5solFor6o"}) as (read_stream, write_stream, _):
        async with streamablehttp_client("http://localhost:9382/mcp/") as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(f"{tools.tools=}")
                response = await session.call_tool(name="ragflow_retrieval", arguments={"dataset_ids": ["bc4177924a7a11f09eff238aa5c10c94"], "document_ids": [], "question": "How to install neovim?"})
                print(f"Tool response: {response.model_dump()}")
    except Exception as e:
        print(e)


if __name__ == "__main__":
    from anyio import run

    run(main)
