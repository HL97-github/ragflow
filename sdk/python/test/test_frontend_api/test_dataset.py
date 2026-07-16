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
    提供数据集相关前端接口测试，覆盖创建、列表、重名、非法名称和更新参数校验等场景。

主要内容：
    通过共用辅助函数调用数据集接口，并使用 pytest 断言返回码来验证服务端行为是否符合预期。

使用方式：
    在测试环境准备完成后运行本文件中的用例，即可检查数据集基础 API 的主要行为。

注意事项：
    部分用例会批量创建大量数据集，执行时间与资源占用相对较高，适合在隔离测试环境中运行。
"""

from common import create_dataset, list_dataset, rm_dataset, update_dataset, DATASET_NAME_LIMIT
import re
import random
import string


def test_dataset(get_auth):
    """验证数据集创建、查询与删除的基本流程。"""
    # 创建数据集。
    res = create_dataset(get_auth, {"name": "test_create_dataset"})
    assert res.get("code") == 0, f"{res.get('message')}"

    # 查询全部数据集。
    page_number = 1
    dataset_list = []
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

    print(f"found {len(dataset_list)} datasets")
    # 删除数据集。
    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")


def test_dataset_1k_dataset(get_auth):
    """验证大量数据集创建与分页查询场景。"""
    # 创建数据集。
    for i in range(1000):
        res = create_dataset(get_auth, {"name": f"test_create_dataset_{i}"})
        assert res.get("code") == 0, f"{res.get('message')}"

    # 查询全部数据集。
    page_number = 1
    dataset_list = []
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

    print(f"found {len(dataset_list)} datasets")
    # 删除数据集。
    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")


def test_duplicated_name_dataset(get_auth):
    """验证重名数据集的命名行为。"""
    # 创建数据集。
    for i in range(20):
        res = create_dataset(get_auth, {"name": "test_create_dataset"})
        assert res.get("code") == 0, f"{res.get('message')}"

    # 查询数据集列表。
    res = list_dataset(get_auth, {"page": 1})
    data = res.get("data")
    if isinstance(data, dict):
        data = data.get("kbs", [])
    dataset_list = []
    pattern = r"^test_create_dataset.*"
    for item in data:
        dataset_name = item.get("name")
        dataset_id = item.get("id")
        dataset_list.append(dataset_id)
        match = re.match(pattern, dataset_name)
        assert match is not None

    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")


def test_invalid_name_dataset(get_auth):
    """验证非法数据集名称会被服务端拒绝。"""
    # 创建非法名称数据集。
    res = create_dataset(get_auth, {"name": 0})
    assert res["code"] != 0

    res = create_dataset(get_auth, {"name": ""})
    assert res["code"] != 0

    long_string = ""

    while len(long_string.encode("utf-8")) <= DATASET_NAME_LIMIT:
        long_string += random.choice(string.ascii_letters + string.digits)

    res = create_dataset(get_auth, {"name": long_string})
    assert res["code"] != 0
    print(res)


def test_update_different_params_dataset_success(get_auth):
    """验证合法更新参数能够成功修改数据集。"""
    # 创建数据集。
    res = create_dataset(get_auth, {"name": "test_create_dataset"})
    assert res.get("code") == 0, f"{res.get('message')}"

    # 查询全部数据集。
    page_number = 1
    dataset_list = []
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

    print(f"found {len(dataset_list)} datasets")
    dataset_id = dataset_list[0]

    res = update_dataset(
        get_auth,
        dataset_id,
        {
            "name": "test_update_dataset",
            "description": "test",
            "permission": "me",
            "chunk_method": "presentation",
            "language": "spanish",
        },
    )
    assert res.get("code") == 0, f"{res.get('message')}"

    # 删除数据集。
    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")


def test_update_different_params_dataset_fail(get_auth):
    """验证非法更新参数会被服务端拒绝。"""
    # 创建数据集。
    res = create_dataset(get_auth, {"name": "test_create_dataset"})
    assert res.get("code") == 0, f"{res.get('message')}"

    # 查询全部数据集。
    page_number = 1
    dataset_list = []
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

    print(f"found {len(dataset_list)} datasets")
    dataset_id = dataset_list[0]

    res = update_dataset(get_auth, dataset_id, {"id": "xxx"})
    assert res.get("code") == 101

    # 删除数据集。
    if dataset_list:
        res = rm_dataset(get_auth, dataset_list)
        assert res.get("code") == 0, f"{res.get('message')}"
    print(f"{len(dataset_list)} datasets are deleted")
