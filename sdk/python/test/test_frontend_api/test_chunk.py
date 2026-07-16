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

"""
功能概述：
    提供文档解析相关的前端接口测试，覆盖数据集创建、文件上传、解析轮询与清理流程。

主要内容：
    通过辅助函数串联数据集 CRUD、文档上传和解析状态查询，验证文本文档的解析链路是否可用。

使用方式：
    在测试环境配置完成后运行本测试，观察断言结果与输出日志即可确认解析流程是否正常。

注意事项：
    测试会轮询等待文档解析完成，并在结束时清理数据集；运行环境需要可访问对应后端服务。
"""

from common import create_dataset, list_dataset, rm_dataset, upload_file
from common import list_document, get_docs_info, parse_docs
from time import sleep
from timeit import default_timer as timer


def test_parse_txt_document(get_auth):
    """验证文本文件上传后能够被成功解析。"""
    # 创建数据集。
    res = create_dataset(get_auth, {"name": "test_parse_txt_document"})
    assert res.get("code") == 0, f"{res.get('message')}"

    # 查询全部数据集。
    page_number = 1
    dataset_list = []
    dataset_id = None
    while True:
        res = list_dataset(get_auth, {"page": page_number, "page_size": 150})
        data = res.get("data")
        if isinstance(data, dict):
            data = data.get("kbs", [])
        for item in data:
            dataset_id = item.get("id")
            dataset_list.append(dataset_id)
        if len(dataset_list) < page_number * 150:
            break
        page_number += 1

    filename = "ragflow_test.txt"
    res = upload_file(get_auth, dataset_id, f"../test_sdk_api/test_data/{filename}")
    assert res.get("code") == 0, f"{res.get('message')}"

    res = list_document(get_auth, dataset_id)

    doc_id_list = []
    for doc in res["data"]["docs"]:
        doc_id_list.append(doc["id"])

    res = get_docs_info(get_auth, dataset_id, doc_ids=doc_id_list)
    print(doc_id_list)
    doc_count = len(doc_id_list)
    res = parse_docs(get_auth, doc_id_list)

    start_ts = timer()
    while True:
        res = get_docs_info(get_auth, dataset_id, doc_ids=doc_id_list)
        finished_count = 0
        for doc_info in res["data"]:
            if doc_info["progress"] == 1:
                finished_count += 1
        if finished_count == doc_count:
            break
        sleep(1)
    print("time cost {:.1f}s".format(timer() - start_ts))

    # 删除测试中创建的数据集。
    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")
