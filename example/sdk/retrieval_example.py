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
演示如何使用 Python SDK 执行 RAG 检索流程
================================================================================

【这个文件是干什么的？】
    演示如何使用 Python SDK 执行 RAG 检索流程。

    示例会创建数据集、上传并解析文档，然后执行语义检索与关键词增强检索两类查询。

【在项目中的角色】
  - 作为可直接运行的示例脚本，展示 Python SDK 在真实流程中的典型调用顺序。

【几个初学者需要知道的概念】
    设置环境变量后直接运行脚本，即可查看检索命中的分块内容和相似度信息。

    示例包含解析等待逻辑，并会在结束时清理测试数据集。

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
    dataset = rag.create_dataset(name="retrieval_example_dataset")

    # 2. 上传并解析文档，为检索准备内容。
    print("Uploading and parsing document...")
    content = "RAGFlow is an open-source RAG engine based on deep document understanding. It features a streamlined RAG workflow for businesses of any size."
    docs = dataset.upload_documents([{"display_name": "ragflow_info.txt", "blob": content.encode("utf-8")}])
    doc = docs[0]

    # 带超时地等待解析完成。
    print("Parsing document...")
    dataset.async_parse_documents([doc.id])
    MAX_WAIT = 120  # 秒。
    elapsed = 0
    while elapsed < MAX_WAIT:
        doc_status = dataset.list_documents(id=doc.id)[0]
        if doc_status.run == "1" and doc_status.progress >= 1.0:
            break
        print(f"Parsing progress: {doc_status.progress:.2f}")
        time.sleep(2)
        elapsed += 2
    else:
        print("Parsing timed out.")
        sys.exit(-1)
    print("Document parsed and ready for retrieval.")

    # 3. 执行检索（语义搜索）。
    print("\n--- Performing Retrieval ---")
    question = "What is RAGFlow?"
    print(f"Question: {question}")

    # 从一个或多个数据集中检索相关分块。
    chunks = rag.retrieve(dataset_ids=[dataset.id], question=question, top_k=5, similarity_threshold=0.1)

    print(f"Found {len(chunks)} relevant chunks:")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1}:")
        print(f"Content: {chunk.content[:200]}...")
        print(f"Similarity Score: {chunk.similarity:.4f}")
        print(f"Source Document: {chunk.document_name}")

    # 4. 使用附加参数再次执行检索。
    print("\n--- Performing Retrieval with Keyword Search ---")
    chunks = rag.retrieve(
        dataset_ids=[dataset.id],
        question="workflow for businesses",
        top_k=3,
        keyword=True,  # 在语义检索之外额外启用关键词检索。
    )
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i + 1}: {chunk.content[:100]}... (Score: {chunk.similarity:.4f})")

    # 清理示例资源。
    print("\nCleaning up...")
    rag.delete_datasets(ids=[dataset.id])

    print("Retrieval example done.")
    sys.exit(0)

except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit(-1)
