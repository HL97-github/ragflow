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
演示如何通过 Python SDK 在数据集中管理分块，包括新增、查询、更新和删除
================================================================================

【这个文件是干什么的？】
    演示如何通过 Python SDK 在数据集中管理分块，包括新增、查询、更新和删除。

    示例会创建数据集、上传文档、触发解析、等待完成、手动新增分块并执行后续维护操作。

【在项目中的角色】
  - 作为可直接运行的示例脚本，展示 Python SDK 在真实流程中的典型调用顺序。

【几个初学者需要知道的概念】
    设置环境变量后运行脚本，即可查看文档解析和分块管理的完整流程。

    解析流程包含超时等待逻辑；脚本结束时会清理创建出的测试数据集。

【谁调用它？】
  - 由开发者手动运行，用来学习接口、验证环境或作为二次开发起点。
================================================================================
"""

from ragflow_sdk import RAGFlow
import sys
import time
import os

HOST_ADDRESS = os.environ.get("RAGFLOW_HOST_ADDRESS", "http://127.0.0.1")
API_KEY = os.environ.get("RAGFLOW_API_KEY", "ragflow-IzZmY1MGVhYTBhMjExZWZiYTdjMDI0Mm")

try:
    rag = RAGFlow(api_key=API_KEY, base_url=HOST_ADDRESS)

    # 1. 创建数据集。
    print("Creating dataset...")
    dataset = rag.create_dataset(name="chunk_example_dataset")

    # 2. 上传文档。
    print("Uploading document...")
    # 这里使用简单文本内容作为示例文档。
    content = "RAGFlow is an open-source RAG (Retrieval-Augmented Generation) engine based on deep document understanding."
    docs = dataset.upload_documents([{"display_name": "sample.txt", "blob": content.encode("utf-8")}])
    doc = docs[0]

    # 3. 解析文档。
    # 如果后续想执行手动分块操作，通常需要先完成文档解析。
    print("Parsing document...")
    dataset.async_parse_documents([doc.id])

    # 带超时地等待解析完成。
    MAX_WAIT = 120  # 秒。
    elapsed = 0
    while elapsed < MAX_WAIT:
        doc_status = dataset.list_documents(id=doc.id)[0]
        if doc_status.run == "1" and doc_status.progress >= 1.0:
            print("Parsing completed.")
            break
        print(f"Parsing progress: {doc_status.progress:.2f}")
        time.sleep(2)
        elapsed += 2
    else:
        print("Parsing timed out.")
        sys.exit(-1)

    # 4. 手动新增一个分块。
    print("Adding a manual chunk...")
    chunk = doc.add_chunk(content="RAGFlow features a streamlined RAG workflow.")
    print(f"Added chunk ID: {chunk.id}")

    # 5. 列出分块。
    print("Listing chunks...")
    chunks = doc.list_chunks(page=1, page_size=10)
    print(f"Total chunks found: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"Chunk {i}: {c.content[:50]}...")

    # 6. 更新分块。
    print("Updating chunk...")
    chunk.update({"content": "RAGFlow features a streamlined and powerful RAG workflow."})

    # 7. 删除分块。
    print("Deleting chunk...")
    doc.delete_chunks([chunk.id])

    # 清理示例资源。
    print("Cleaning up dataset...")
    rag.delete_datasets(ids=[dataset.id])

    print("Chunk example done.")
    sys.exit(0)

except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit(-1)
