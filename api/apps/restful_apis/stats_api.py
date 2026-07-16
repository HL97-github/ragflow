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
Stats（使用统计）REST API
================================================================================

【这个文件是干什么的？】
  提供租户维度的使用统计接口，例如访问量、活跃用户、耗时、Token 消耗、对话轮次和点赞数。

【在项目中的角色】
  - 为系统统计面板提供统一的时间序列数据入口。
  - 将底层统计结果整理成前端图表更易消费的结构。

【几个初学者需要知道的概念】
  - PV/UV：页面访问量与独立访问用户数。
  - Token 消耗：模型请求与响应中累计使用的 token 数量。
  - Canvas 过滤：带 `canvas_id` 参数时，统计会按 Agent 维度收窄。

【谁调用它？】
  - 系统统计面板和相关图表页。
================================================================================
"""

from datetime import datetime, timedelta
from quart import request
from api.db.services.api_service import API4ConversationService
from api.db.services.user_service import UserTenantService
from api.utils.api_utils import get_data_error_result, get_json_result, server_error_response
from api.apps import login_required, current_user


@manager.route("/system/stats", methods=["GET"])  # noqa: F821
@login_required
def stats():
    """处理统计。"""
    try:
        tenants = UserTenantService.query(user_id=current_user.id)
        if not tenants:
            return get_data_error_result(message="Tenant not found!")
        objs = API4ConversationService.stats(
            tenants[0].tenant_id,
            request.args.get("from_date", (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d 00:00:00")),
            request.args.get("to_date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "agent" if "canvas_id" in request.args else None,
        )

        res = {"pv": [], "uv": [], "speed": [], "tokens": [], "round": [], "thumb_up": []}

        for obj in objs:
            dt = obj["dt"]
            res["pv"].append((dt, obj["pv"]))
            res["uv"].append((dt, obj["uv"]))
            res["speed"].append((dt, float(obj["tokens"]) / (float(obj["duration"]) + 0.1)))  # +0.1 to avoid division by zero
            res["tokens"].append((dt, float(obj["tokens"]) / 1000.0))  # convert to thousands
            res["round"].append((dt, obj["round"]))
            res["thumb_up"].append((dt, obj["thumb_up"]))

        return get_json_result(data=res)
    except Exception as e:
        return server_error_response(e)
