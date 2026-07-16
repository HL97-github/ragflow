"""
================================================================================
定义数据源连接器共用的异常类型。
================================================================================

【这个文件是干什么的？】
  定义数据源连接器共用的异常类型。

【在项目中的角色】
  它把“缺凭证”“配置不合法”“权限不足”“凭证过期”等常见失败模式标准化，方便调用方区分处理。

【几个初学者需要知道的概念】
  - 连接器初始化阶段更常抛配置类异常。
  - 运行期访问外部系统时更常出现权限或限流类异常。
  - 自定义异常比直接抛通用 `Exception` 更利于 API 层返回明确错误。

【谁调用它？】
  各个 Connector、配置校验逻辑、公共重试/限流工具，以及 API 层错误处理代码。
================================================================================
"""

class ConnectorMissingCredentialError(Exception):
    """缺少连接器凭证时抛出的异常。"""

    def __init__(self, connector_name: str):
        super().__init__(f"Missing credentials for {connector_name}")


class ConnectorValidationError(Exception):
    """连接器配置校验异常。"""

    pass


class CredentialExpiredError(Exception):
    """凭证过期异常。"""

    pass


class InsufficientPermissionsError(Exception):
    """权限不足异常。"""

    pass


class UnexpectedValidationError(Exception):
    """非预期的校验异常。"""

    pass


class RateLimitTriedTooManyTimesError(Exception):
    pass
