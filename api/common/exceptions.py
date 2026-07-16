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
管理端（Admin）相关自定义异常
================================================================================

【这个文件是干什么的？】
  定义管理员接口里会抛出的一组业务异常：用户不存在、用户已存在、不能删管理员等。
  用「专属异常类」而不是随便 raise Exception，方便上层统一捕获并映射成 HTTP 状态码。

【在项目中的角色】
  - 供管理员 API / 用户管理服务使用。
  - 每个子类带好默认 message 与 code（如 404、409、403）。

【几个初学者需要知道的概念】
  - 自定义异常：继承 Exception（或这里的 AdminException），在 `except XxxError` 时可按类型分支处理。
  - HTTP 状态码粗略对应：404 未找到、409 冲突、403 禁止、400 通用错误请求。
  - `super().__init__(message)`：把错误信息交给父类，这样 `str(e)` / traceback 也能看到。

【谁调用它？】
  - 管理台用户增删改查逻辑；路由层 catch 后转成 JSON 错误响应。
================================================================================
"""


class AdminException(Exception):
    """管理端异常基类：附带 type/code/message，便于统一转成 API 错误。"""

    def __init__(self, message, code=400):
        """初始化实例。"""
        super().__init__(message)
        self.type = "admin"  # 标记异常来源，前端或网关可据此区分
        self.code = code
        self.message = message


class UserNotFoundError(AdminException):
    """指定用户名在系统中不存在（HTTP 404）。"""

    def __init__(self, username):

        """初始化实例。"""
        super().__init__(f"User '{username}' not found", 404)


class UserAlreadyExistsError(AdminException):
    """用户名已存在，无法再创建（HTTP 409 冲突）。"""

    def __init__(self, username):

        """初始化实例。"""
        super().__init__(f"User '{username}' already exists", 409)


class CannotDeleteAdminError(AdminException):
    """试图删除管理员账号时拒绝（HTTP 403）。"""

    def __init__(self):

        """初始化实例。"""
        super().__init__("Cannot delete admin account", 403)


class NotAdminError(AdminException):
    """当前用户不是管理员，无权做管理操作（HTTP 403）。"""

    def __init__(self, username):

        """初始化实例。"""
        super().__init__(f"User '{username}' is not admin", 403)
