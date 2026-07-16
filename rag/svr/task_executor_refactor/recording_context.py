#
#  版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
#  本文件遵循 Apache License 2.0（下称“许可证”）发布；
#  除非遵循该许可证，否则不得使用此文件。
#  你可以在下述地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或以书面形式另行约定，否则本软件
#  均按“原样”分发，不附带任何明示或暗示担保，
#  包括但不限于任何形式的明示或暗示条件与保证。
#  有关权限与限制的具体条款，请参见许可证正文。
#  许可证中的限制条款同样适用。

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明任务执行器中“记录上下文”的抽象、实现与上下文绑定逻辑。
  - 为正式执行路径收集中间结果、计时信息与函数返回值。
  - 为 dry-run 对比流程提供统一的数据读取入口。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`BaseRecordingContext`、`RecordingContext`、`NullRecordingContext`、`timed_with_recording`
  - 同时提供上下文变量管理与计时装饰器能力。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import contextvars
import functools
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Tuple


class BaseRecordingContext(ABC):
    """
    概述：
        定义记录上下文的抽象接口。

    职责：
    - 约束真实记录实现与空实现之间的统一方法集合。
    - 让生产路径与 dry-run 路径通过同一抽象进行多态协作。

    继承关系：
        基类：`ABC`

    补充说明：
        这里只描述接口职责，不承载具体存储逻辑。
    """

    @abstractmethod
    def record(self, key: str, value: Any) -> None:
        """按键记录一个值。"""

    @abstractmethod
    def save_func_return_value(self, func_name: str, return_value: Any) -> None:
        """把函数返回值追加到对应函数名的记录列表中。"""

    @abstractmethod
    def get_func_return_values(self, func_name: str) -> List[Any]:
        """获取指定函数已记录的返回值列表。"""

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any:
        """按键获取已记录的值。"""

    @abstractmethod
    def get_all_func_return_values(self) -> Dict[str, Any]:
        """获取全部已记录数据。"""

    @abstractmethod
    def has(self, key: str) -> bool:
        """检查某个键是否已经存在于记录数据中。"""

    @abstractmethod
    def clear(self) -> None:
        """清空全部记录数据。"""

    @abstractmethod
    def reset(self) -> None:
        """清空全部记录数据与计时结果。"""

    @abstractmethod
    @contextmanager
    def measure(self, name: str):
        """提供一个用于记录耗时的上下文管理器。"""

    @abstractmethod
    def __repr__(self) -> str:
        """返回当前对象的字符串表示。"""


class RecordingContext(BaseRecordingContext):
    """
    概述：
        保存正式执行路径中的真实结果，供后续对比使用。

    职责：
    - 维护键值记录、函数返回值记录与计时结果。
    - 为比较器提供可重复读取的执行快照。

    继承关系：
        基类：`BaseRecordingContext`

    补充说明：
        该实现会真实分配内存并保存数据，适合 dry-run 对照场景。
    """

    def __init__(self) -> None:
        """初始化一个新的可记录上下文实例。"""
        self._data: Dict[str, Any] = {}
        self.records: List[Tuple[str, float]] = []

    def record(self, key: str, value: Any) -> None:
        """按键写入记录值，重复键会覆盖旧值。"""
        self._data[key] = value

    def save_func_return_value(self, func_name: str, return_value: Any) -> None:
        """把函数返回值追加到对应函数名的列表中。"""
        if func_name not in self._data:
            self._data[func_name] = []
        self._data[func_name].append(return_value)

    def get_func_return_values(self, func_name: str) -> List[Any]:
        """获取指定函数名对应的返回值记录列表。"""
        return self._data.get(func_name, [])

    def get(self, key: str, default: Any = None) -> Any:
        """按键读取记录值，不存在时返回默认值。"""
        return self._data.get(key, default)

    def get_all_func_return_values(self) -> Dict[str, Any]:
        """获取全部记录数据的浅拷贝。"""
        return dict(self._data)

    def has(self, key: str) -> bool:
        """检查指定键是否已经存在。"""
        return key in self._data

    def clear(self) -> None:
        """清空全部记录数据与计时记录。"""
        self._data.clear()
        self.records.clear()

    @contextmanager
    def measure(self, name: str):
        """返回一个计时上下文，并把耗时记录到 `records` 中。"""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.records.append((name, elapsed))

    def reset(self) -> None:
        """重置当前上下文，效果等同于清空全部记录。"""
        self.clear()

    def __repr__(self) -> str:
        """返回 `RecordingContext` 的调试字符串。"""
        return f"RecordingContext({self._data})"


class NullRecordingContext(BaseRecordingContext):
    """
    概述：
        提供一个不做真实存储的空记录上下文。

    职责：
    - 接受与 `RecordingContext` 相同的调用接口。
    - 在生产路径中避免无意义的数据分配与保留。

    继承关系：
        基类：`BaseRecordingContext`

    补充说明：
        该实现适合无需保留对比数据的正式运行场景。
    """

    __slots__ = ()

    def record(self, key: str, value: Any) -> None:
        """忽略记录请求，不保存任何值。"""
        pass

    def save_func_return_value(self, func_name: str, return_value: Any) -> None:
        """忽略函数返回值记录请求。"""
        pass

    def get_func_return_values(self, func_name: str) -> List[Any]:
        """返回空列表，表示没有保存任何函数返回值。"""
        return []

    def get(self, key: str, default: Any = None) -> Any:
        """直接返回调用方提供的默认值。"""
        return default

    def get_all_func_return_values(self) -> Dict[str, Any]:
        """返回空字典，表示没有保存任何数据。"""
        return {}

    def has(self, key: str) -> bool:
        """始终返回 `False`，表示没有任何键存在。"""
        return False

    def clear(self) -> None:
        """空实现，保持无状态行为。"""
        pass

    def reset(self) -> None:
        """空实现，保持无状态行为。"""
        pass

    @contextmanager
    def measure(self, name: str):
        """返回一个空计时上下文，不记录任何耗时。"""
        yield

    def __repr__(self) -> str:
        """返回空记录上下文的调试字符串。"""
        return "NullRecordingContext()"


# 模块级单例，避免重复分配对象。
_NULL_RECORDING_CONTEXT = NullRecordingContext()


# 用于协程与线程隔离的上下文变量。
_recording_ctx_var: contextvars.ContextVar[BaseRecordingContext] = contextvars.ContextVar("recording_context")


def get_recording_context() -> BaseRecordingContext:
    """获取当前执行上下文绑定的记录上下文。"""
    context = _recording_ctx_var.get(None)
    if context is None:
        raise RuntimeError("no context")
    return context


def set_recording_context(ctx: BaseRecordingContext) -> None:
    """把记录上下文绑定到当前执行环境。"""
    _recording_ctx_var.set(ctx)


@contextmanager
def recording_context_manager(ctx: BaseRecordingContext = None):
    """以上下文管理器方式设置并恢复记录上下文。"""
    if ctx is None:
        ctx = RecordingContext()
    token = _recording_ctx_var.set(ctx)
    try:
        yield ctx
    finally:
        _recording_ctx_var.reset(token)


def timed_with_recording(
    func: Callable = None,
    *,
    recording_context: BaseRecordingContext = None,
) -> Callable:
    """为函数补充自动计时能力，并把耗时写入当前记录上下文。"""
    from common.decorator import timing

    if func is not None and callable(func):
        # 支持直接以 @timed_with_recording 形式使用。
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """包装被装饰函数，并自动接入当前记录上下文。"""
            ctx = recording_context or get_recording_context()
            if ctx is not None:
                return timing(context=ctx)(func)(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper

    # 支持以 @timed_with_recording(...) 形式带参数使用。
    def decorator(the_func: Callable) -> Callable:
        """创建带显式上下文参数的计时装饰器。"""
        @functools.wraps(the_func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """包装被装饰函数，并按需使用显式传入的记录上下文。"""
            ctx = recording_context or get_recording_context()
            if ctx is not None:
                return timing(context=ctx)(the_func)(*args, **kwargs)
            return the_func(*args, **kwargs)

        return wrapper

    return decorator
