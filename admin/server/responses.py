"""
================================================================================
管理端统一响应封装
================================================================================

【这个文件是干什么的？】
  提供管理端接口统一使用的成功响应与失败响应构造函数。
【在项目中的角色】
  - 避免各个路由重复拼接 JSON 返回结构
  - 统一 `code`、`message`、`data` 三段式响应格式
【几个初学者需要知道的概念】
  - `jsonify`：Flask 用来把字典转换成 JSON 响应
  - 响应封装：把重复的返回格式抽成公共函数，便于维护
【谁调用它？】
  - `routes.py` 中几乎所有管理端接口处理函数
================================================================================
"""
#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  采用 Apache License 2.0 许可证（下称“许可证”）；
#  除非遵守该许可证，否则你不能使用此文件。
#  你可以在以下地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，本软件按“原样”分发，
#  不附带任何明示或暗示担保或条件。
#  许可证中关于权限和限制的具体语言同样适用于此文件。
#
from flask import jsonify


def success_response(data=None, message="Success", code=0):
    """
    构造统一格式的成功响应。

    关键参数：
        data: 业务数据主体，默认 `None`。
        message: 成功提示信息，默认 `"Success"`。
        code: 业务状态码，默认 `0`。
    返回：
        一个 Flask JSON 响应对象，以及固定的 HTTP 200 状态码。
    """
    return jsonify({"code": code, "message": message, "data": data}), 200


def error_response(message="Error", code=-1, data=None):
    """
    构造统一格式的失败响应。

    关键参数：
        message: 错误提示信息，默认 `"Error"`。
        code: 业务错误码，默认 `-1`。
        data: 附带的错误数据，默认 `None`。
    返回：
        一个 Flask JSON 响应对象，以及固定的 HTTP 400 状态码。
    """
    return jsonify({"code": code, "message": message, "data": data}), 400
