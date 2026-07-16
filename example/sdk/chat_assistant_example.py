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
================================================================================
演示如何使用 Python SDK 创建聊天助手、管理会话，并分别执行普通对话与流式对话
================================================================================

【这个文件是干什么的？】
    演示如何使用 Python SDK 创建聊天助手、管理会话，并分别执行普通对话与流式对话。

    示例会依次创建数据集、创建聊天助手、建立会话、执行问答、列出会话并清理资源。

【在项目中的角色】
  - 作为可直接运行的示例脚本，展示 Python SDK 在真实流程中的典型调用顺序。

【几个初学者需要知道的概念】
    设置 `RAGFLOW_HOST_ADDRESS` 与 `RAGFLOW_API_KEY` 环境变量后运行脚本，即可观察完整流程。

    示例中的 `llm_id` 需要替换为实际可用模型；脚本结束时会删除创建出的测试资源。

【谁调用它？】
  - 由开发者手动运行，用来学习接口、验证环境或作为二次开发起点。
================================================================================
"""

from ragflow_sdk import RAGFlow
import sys
import os

HOST_ADDRESS = os.environ.get("RAGFLOW_HOST_ADDRESS", "http://127.0.0.1")
API_KEY = os.environ.get("RAGFLOW_API_KEY", "ragflow-IzZmY1MGVhYTBhMjExZWZiYTdjMDI0Mm")

try:
    rag = RAGFlow(api_key=API_KEY, base_url=HOST_ADDRESS)

    # 1. 创建一个供助手使用的数据集。
    print("Creating dataset...")
    dataset = rag.create_dataset(name="assistant_example_dataset")

    # 2. 创建聊天助手。
    print("Creating chat assistant...")
    assistant = rag.create_chat(
        name="Test Assistant",
        dataset_ids=[dataset.id],
        llm_id="deepseek-chat",  # 示例模型 ID，请替换成你的实际模型。
        prompt_config={"system": "You are a helpful assistant."},
    )
    print(f"Assistant created: {assistant.name} (ID: {assistant.id})")

    # 3. 创建会话。
    print("Creating a new session...")
    session = assistant.create_session(name="Example Session")
    print(f"Session created: {session.name} (ID: {session.id})")

    # 4. 进行普通对话（非流式）。
    print("\n--- Standard Chat ---")
    question = "What is RAGFlow?"
    print(f"User: {question}")

    # `ask` 会返回 `Message` 对象生成器。
    # 当 `stream=False` 时，生成器只会产出一次完整回答。
    for message in session.ask(question=question, stream=False):
        print(f"Assistant: {message.content}")
        if hasattr(message, "reference") and message.reference:
            print(f"References used: {len(message.reference)} chunks")

    # 5. 进行流式对话。
    print("\n--- Streaming Chat ---")
    question = "Tell me more about its features."
    print(f"User: {question}")
    print("Assistant: ", end="", flush=True)

    for message in session.ask(question=question, stream=True):
        # 在流式模式下，`message.content` 通常表示新增片段，
        # 也可能表示截至当前的完整内容，具体取决于 SDK 的实现方式。
        # 结合当前 RAGFlow SDK 的行为，这里一般会持续收到增量内容。
        print(message.content, end="", flush=True)
    print("\n")

    # 6. 列出当前助手的会话。
    print("Listing sessions for this assistant...")
    sessions = assistant.list_sessions(page=1, page_size=10)
    for s in sessions:
        print(f"- {s.name} (ID: {s.id})")

    # 清理示例资源。
    print("\nCleaning up...")
    assistant.delete_sessions(ids=[session.id])
    rag.delete_chats(ids=[assistant.id])
    rag.delete_datasets(ids=[dataset.id])

    print("Chat assistant example done.")
    sys.exit(0)

except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit(-1)
