"""
================================================================================
提供跨 Connector 复用的重试装饰器和带重试的 HTTP 请求辅助函数。
================================================================================

【这个文件是干什么的？】
  提供跨 Connector 复用的重试装饰器和带重试的 HTTP 请求辅助函数。

【在项目中的角色】
  它把“外部 API 调用容易抖动、超时、偶发失败”的处理方式统一起来，避免每个 Connector 各写一套。

【几个初学者需要知道的概念】
  - 重试通常用于临时性失败，不适合掩盖明确的业务错误。
  - 指数退避（backoff）可以减少高频重试对外部服务造成的冲击。
  - 这类工具通常和限流工具配合使用。

【谁调用它？】
  Bitbucket 等具体 Connector，以及所有需要对外部 HTTP 调用做弹性处理的公共代码。
================================================================================
"""

from collections.abc import Callable
import logging
from logging import Logger
from typing import Any
from typing import cast
from typing import TypeVar
import requests
from retry import retry

from common.data_source.config import REQUEST_TIMEOUT_SECONDS


F = TypeVar("F", bound=Callable[..., Any])
logger = logging.getLogger(__name__)


def retry_builder(
    tries: int = 20,
    delay: float = 0.1,
    max_delay: float | None = 60,
    backoff: float = 2,
    jitter: tuple[float, float] | float = 1,
    exceptions: type[Exception] | tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """为外部 API 调用构建通用重试包装/装饰器。
    当请求因限流、偶发抖动或其他临时原因失败时，会使用带抖动的指数退避进行重试。"""

    def retry_with_default(func: F) -> F:
        @retry(
            tries=tries,
            delay=delay,
            max_delay=max_delay,
            backoff=backoff,
            jitter=jitter,
            logger=cast(Logger, logger),
            exceptions=exceptions,
        )
        def wrapped_func(*args: list, **kwargs: dict[str, Any]) -> Any:
            return func(*args, **kwargs)

        return cast(F, wrapped_func)

    return retry_with_default


def request_with_retries(
    method: str,
    url: str,
    *,
    data: dict[str, Any] | None = None,
    headers: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    stream: bool = False,
    tries: int = 8,
    delay: float = 1,
    backoff: float = 2,
) -> requests.Response:
    @retry(tries=tries, delay=delay, backoff=backoff, logger=cast(Logger, logger))
    def _make_request() -> requests.Response:
        response = requests.request(
            method=method,
            url=url,
            data=data,
            headers=headers,
            params=params,
            timeout=timeout,
            stream=stream,
        )
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError:
            logging.exception(
                "Request failed:\n%s",
                {
                    "method": method,
                    "url": url,
                    "data": data,
                    "headers": headers,
                    "params": params,
                    "timeout": timeout,
                    "stream": stream,
                },
            )
            raise
        return response

    return _make_request()
