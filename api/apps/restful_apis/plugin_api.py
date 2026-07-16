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
Plugin（插件工具）REST API
================================================================================

【这个文件是干什么的？】
  提供系统已加载插件工具的查询接口，返回可供 Agent 使用的插件元数据。

【在项目中的角色】
  - 给前端画布或工具选择面板提供“有哪些插件工具可选”的数据来源。
  - 作为 `GlobalPluginManager` 的轻量 REST 包装层。

【几个初学者需要知道的概念】
  - Plugin Tool：可被 Agent 调用的插件化工具能力。
  - Metadata：前端展示工具名、参数和说明时依赖的描述信息。
  - GlobalPluginManager：集中管理当前进程里已注册插件工具的对象。

【谁调用它？】
  - Agent 画布中的工具选择界面。
================================================================================
"""

from quart import Response
from api.apps import login_required
from api.utils.api_utils import get_json_result
from agent.plugin import GlobalPluginManager


@manager.route("/plugin/tools", methods=["GET"])  # noqa: F821
@login_required
def llm_tools() -> Response:
    """处理LLMtools。"""
    tools = GlobalPluginManager.get_llm_tools()
    tools_metadata = [t.get_metadata() for t in tools]

    return get_json_result(data=tools_metadata)
