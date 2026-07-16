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
功能概述：
    提供前端接口测试共用的请求辅助函数，覆盖数据集、文档上传和解析等基础操作。

主要内容：
    定义若干面向 HTTP 接口的轻量函数，统一拼装测试请求所需的 URL、鉴权头和参数结构。

使用方式：
    测试用例可直接导入本模块函数，避免在每个测试文件中重复编写请求样板代码。

注意事项：
    这些辅助函数直接返回服务端 JSON 数据，不做额外封装或容错，调用方需要自行断言结果。
"""

import os

import requests

HOST_ADDRESS = os.getenv("HOST_ADDRESS", "http://127.0.0.1:9380")
API_VERSION = "v1"
DATASETS_API_URL = f"/api/{API_VERSION}/datasets"

DATASET_NAME_LIMIT = 128


def create_dataset(auth, payload=None):
    """调用接口创建数据集。"""
    url = f"{HOST_ADDRESS}{DATASETS_API_URL}"
    res = requests.post(url=url, headers={"Content-Type": "application/json"}, auth=auth, json=payload)
    return res.json()


def list_dataset(auth, params=None):
    """调用接口查询数据集列表。"""
    url = f"{HOST_ADDRESS}{DATASETS_API_URL}"
    res = requests.get(url=url, headers={"Content-Type": "application/json"}, auth=auth, params=params)
    return res.json()


def rm_dataset(auth, dataset_ids):
    """调用接口删除指定数据集。"""
    url = f"{HOST_ADDRESS}{DATASETS_API_URL}"
    res = requests.delete(url=url, headers={"Content-Type": "application/json"}, auth=auth, json={"ids": dataset_ids})
    return res.json()


def update_dataset(auth, dataset_id, payload=None):
    """调用接口更新指定数据集。"""
    url = f"{HOST_ADDRESS}{DATASETS_API_URL}/{dataset_id}"
    res = requests.put(url=url, headers={"Content-Type": "application/json"}, auth=auth, json=payload)
    return res.json()


def upload_file(auth, dataset_id, path):
    """向指定数据集上传本地文件。"""
    authorization = {"Authorization": auth}
    url = f"{HOST_ADDRESS}/v1/document/upload"
    json_req = {
        "kb_id": dataset_id,
    }

    file = {"file": open(f"{path}", "rb")}

    res = requests.post(url=url, headers=authorization, files=file, data=json_req)
    return res.json()


def list_document(auth, dataset_id):
    """列出指定数据集下的文档。"""
    authorization = {"Authorization": auth}
    url = f"{HOST_ADDRESS}/v1/document/list?id={dataset_id}"
    json = {}
    res = requests.post(url=url, headers=authorization, json=json)
    return res.json()


def get_docs_info(auth, dataset_id, doc_ids=None, doc_id=None):
    """
    功能概述：
        根据文档 ID 或文档 ID 列表查询文档详情。

    参数说明：
        `auth` 为鉴权信息，`dataset_id` 为数据集 ID，`doc_ids` 与 `doc_id` 二选一使用。

    返回结果：
        返回服务端原始 JSON 响应。

    注意事项：
        `doc_id` 与 `doc_ids` 不能同时传入，否则会抛出 `ValueError`。
    """
    # 校验 `doc_id` 和 `doc_ids` 不能同时使用。
    if doc_id and doc_ids:
        raise ValueError("Cannot use both 'id' and 'ids' parameters at the same time.")

    authorization = {"Authorization": auth}
    params = {}
    if doc_ids:
        # 多个文档 ID 通过重复查询参数传递。
        for id in doc_ids:
            params.append(("ids", id))
    elif doc_id:
        # 单个文档 ID 通过 `id` 参数传递。
        params["id"] = doc_id

    # 数据集接口使用 `/api/v1` 前缀。
    url = f"{HOST_ADDRESS}/api/v1/datasets/{dataset_id}/documents"
    res = requests.get(url=url, headers=authorization, params=params)
    return res.json()


def parse_docs(auth, doc_ids):
    """调用接口触发文档解析。"""
    authorization = {"Authorization": auth}
    json_req = {"doc_ids": doc_ids, "run": 1}
    url = f"{HOST_ADDRESS}/api/v1/documents/ingest"
    res = requests.post(url=url, headers=authorization, json=json_req)
    return res.json()


def parse_file(auth, document_id):
    """为单文档解析预留占位函数。"""
    pass
