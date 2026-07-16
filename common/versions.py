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
版本号读取工具（优先读 VERSION，其次回退到 git describe）
================================================================================

【这个文件是干什么的？】
  负责获取当前 RAGFlow 的版本信息，并在模块内做一次缓存。

【在项目中的角色】
  - 给接口、日志、诊断页面或命令行提供统一版本号来源。
  - 部署环境若带有 `VERSION` 文件，优先使用它；开发环境则可回退到 git 标签描述。

【几个初学者需要知道的概念】
  - `git describe` 会根据最近的 tag 和当前提交，生成一个便于识别的版本字符串。
  - 模块级缓存可避免每次都重复读文件或执行子进程命令。

【谁调用它？】
  - 需要显示或记录当前程序版本的启动、接口或运维相关逻辑。
================================================================================
"""

import os
import subprocess

RAGFLOW_VERSION_INFO = "unknown"


def get_ragflow_version() -> str:
    """返回当前版本号，优先读 `VERSION` 文件，否则回退到 git 信息。"""
    global RAGFLOW_VERSION_INFO
    if RAGFLOW_VERSION_INFO != "unknown":
        return RAGFLOW_VERSION_INFO
    version_path = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir, "VERSION"))
    if os.path.exists(version_path):
        with open(version_path, "r") as f:
            RAGFLOW_VERSION_INFO = f.read().strip()
    else:
        RAGFLOW_VERSION_INFO = get_closest_tag_and_count()
    return RAGFLOW_VERSION_INFO


def get_closest_tag_and_count():
    """使用 `git describe` 生成最接近当前提交的版本描述。"""
    try:
        # 读取当前提交对应的最近版本标签信息。
        version_info = subprocess.check_output(["git", "describe", "--tags", "--match=v*", "--first-parent", "--always"]).strip().decode("utf-8")
        return version_info
    except Exception:
        return "unknown"
