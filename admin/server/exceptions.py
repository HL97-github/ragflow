"""
================================================================================
管理端异常定义
================================================================================

【这个文件是干什么的？】
  定义管理端服务使用的专用异常类型，统一表达权限、用户不存在、重复创建等错误。
【在项目中的角色】
  - 为 `auth.py`、`routes.py`、`services.py` 提供统一异常语义
  - 让路由层可以把业务异常映射成固定响应码
【几个初学者需要知道的概念】
  - 自定义异常：通过继承 `Exception` 扩展更明确的业务错误类型
  - HTTP 状态码：这里会把错误码保存在异常对象上，供接口层使用
【谁调用它？】
  - 管理端鉴权逻辑
  - 用户、角色、配置、沙箱等业务管理逻辑
================================================================================
"""


class AdminException(Exception):
    """管理端通用业务异常，附带可返回给接口层的状态码。"""

    def __init__(self, message, code=400):
        """
        初始化管理端异常。

        关键参数：
            message: 错误信息文本。
            code: 业务错误码或 HTTP 风格状态码，默认 `400`。
        返回：
            无。
        """
        super().__init__(message)
        self.code = code
        self.message = message


class UserNotFoundError(AdminException):
    """表示目标用户不存在。"""

    def __init__(self, username):
        """
        用不存在的用户名构造异常消息。

        关键参数：
            username: 未找到的用户名或邮箱。
        返回：
            无。
        """
        super().__init__(f"User '{username}' not found", 404)


class UserAlreadyExistsError(AdminException):
    """表示尝试创建的用户已经存在。"""

    def __init__(self, username):
        """
        用已存在的用户名构造异常消息。

        关键参数：
            username: 已存在的用户名或邮箱。
        返回：
            无。
        """
        super().__init__(f"User '{username}' already exists", 409)


class CannotDeleteAdminError(AdminException):
    """表示默认管理员账号不允许被删除。"""

    def __init__(self):
        """
        初始化“禁止删除管理员”异常。

        返回：
            无。
        """
        super().__init__("Cannot delete admin account", 403)
