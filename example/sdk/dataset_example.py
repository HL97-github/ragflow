#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
演示如何通过 Python SDK 对数据集执行增删改查操作
================================================================================

【这个文件是干什么的？】
    演示如何通过 Python SDK 对数据集执行增删改查操作。

    示例会创建数据集、更新数据集、打印结果，并在结束前删除创建出的数据集。

【在项目中的角色】
  - 作为可直接运行的示例脚本，展示 Python SDK 在真实流程中的典型调用顺序。

【几个初学者需要知道的概念】
    根据实际部署地址和 API Key 调整脚本中的配置后，直接运行即可观察完整流程。

    本脚本会删除示例中创建的数据集，适合在测试环境中执行。

【谁调用它？】
  - 由开发者手动运行，用来学习接口、验证环境或作为二次开发起点。
================================================================================
"""

from ragflow_sdk import RAGFlow
import sys

HOST_ADDRESS = "http://127.0.0.1"
API_KEY = "ragflow-IzZmY1MGVhYTBhMjExZWZiYTdjMDI0Mm"

try:
    # 创建 RAGFlow 客户端实例。
    ragflow_instance = RAGFlow(api_key=API_KEY, base_url=HOST_ADDRESS)

    # 创建数据集实例。
    dataset_instance = ragflow_instance.create_dataset(name="dataset_instance")

    # 更新数据集实例。
    updated_message = {"name": "updated_dataset"}
    updated_dataset = dataset_instance.update(updated_message)

    # 获取并打印数据集信息。
    print(dataset_instance)
    print(updated_dataset)

    # 删除该数据集。
    to_be_deleted_datasets = [dataset_instance.id]
    ragflow_instance.delete_datasets(ids=to_be_deleted_datasets)

    print("test done")
    sys.exit(0)

except Exception as e:
    print(str(e))
    sys.exit(-1)
