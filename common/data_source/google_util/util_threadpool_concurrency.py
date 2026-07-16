"""
================================================================================
提供 Google 相关并发流程会用到的线程安全字典工具。
================================================================================

【这个文件是干什么的？】
  提供 Google 相关并发流程会用到的线程安全字典工具。

【在项目中的角色】
  它解决多线程抓取/同步时共享状态的并发读写问题，尤其适合 Checkpoint 和阶段状态缓存。

【几个初学者需要知道的概念】
  - 普通 `dict` 不是完整的线程安全抽象。
  - 这里通过锁把常见的读写、更新、取值操作包装成原子操作。
  - `MutableMapping` 让它在类型上尽量像一个普通字典。

【谁调用它？】
  Google Drive 的 Checkpoint/阶段状态模型，以及需要在线程池中安全共享字典状态的代码。
================================================================================
"""

import collections.abc
import copy
import threading
from collections.abc import Callable, Iterator, MutableMapping
from typing import Any, TypeVar, overload

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

R = TypeVar("R")
KT = TypeVar("KT")  # Key type
VT = TypeVar("VT")  # Value type
_T = TypeVar("_T")  # Default type


class ThreadSafeDict(MutableMapping[KT, VT]):
    """
    A thread-safe dictionary implementation that uses a lock to ensure thread safety.
    Implements the MutableMapping interface to provide a complete dictionary-like interface.

    Example usage:
        # 创建一个线程安全字典。
        safe_dict: ThreadSafeDict[str, int] = ThreadSafeDict()

        # 基础原子操作。
        safe_dict["key"] = 1
        value = safe_dict["key"]
        del safe_dict["key"]

        # 批量原子操作。
        safe_dict.update({"key1": 1, "key2": 2})
    """

    def __init__(self, input_dict: dict[KT, VT] | None = None) -> None:
        self._dict: dict[KT, VT] = input_dict or {}
        self.lock = threading.Lock()

    def __getitem__(self, key: KT) -> VT:
        with self.lock:
            return self._dict[key]

    def __setitem__(self, key: KT, value: VT) -> None:
        with self.lock:
            self._dict[key] = value

    def __delitem__(self, key: KT) -> None:
        with self.lock:
            del self._dict[key]

    def __iter__(self) -> Iterator[KT]:
        # 返回 key 的快照，避免迭代过程中被并发修改。
        with self.lock:
            return iter(list(self._dict.keys()))

    def __len__(self) -> int:
        with self.lock:
            return len(self._dict)

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(cls.validate, handler(dict[KT, VT]))

    @classmethod
    def validate(cls, v: Any) -> "ThreadSafeDict[KT, VT]":
        if isinstance(v, dict):
            return ThreadSafeDict(v)
        return v

    def __deepcopy__(self, memo: Any) -> "ThreadSafeDict[KT, VT]":
        return ThreadSafeDict(copy.deepcopy(self._dict))

    def clear(self) -> None:
        """以原子方式清空字典中的所有条目。"""
        with self.lock:
            self._dict.clear()

    def copy(self) -> dict[KT, VT]:
        """以原子方式返回字典的浅拷贝。"""
        with self.lock:
            return self._dict.copy()

    @overload
    def get(self, key: KT) -> VT | None: ...

    @overload
    def get(self, key: KT, default: VT | _T) -> VT | _T: ...

    def get(self, key: KT, default: Any = None) -> Any:
        """以原子方式读取值，并支持默认值。"""
        with self.lock:
            return self._dict.get(key, default)

    def pop(self, key: KT, default: Any = None) -> Any:
        """以原子方式删除并返回某个值，可指定默认值。"""
        with self.lock:
            if default is None:
                return self._dict.pop(key)
            return self._dict.pop(key, default)

    def setdefault(self, key: KT, default: VT) -> VT:
        """若 key 缺失，则以原子方式写入默认值。"""
        with self.lock:
            return self._dict.setdefault(key, default)

    def update(self, *args: Any, **kwargs: VT) -> None:
        """以原子方式用另一个映射或 kwargs 更新字典。"""
        with self.lock:
            self._dict.update(*args, **kwargs)

    def items(self) -> collections.abc.ItemsView[KT, VT]:
        """以原子方式返回 `(key, value)` 视图。"""
        with self.lock:
            return collections.abc.ItemsView(self)

    def keys(self) -> collections.abc.KeysView[KT]:
        """以原子方式返回 key 视图。"""
        with self.lock:
            return collections.abc.KeysView(self)

    def values(self) -> collections.abc.ValuesView[VT]:
        """以原子方式返回 value 视图。"""
        with self.lock:
            return collections.abc.ValuesView(self)

    @overload
    def atomic_get_set(self, key: KT, value_callback: Callable[[VT], VT], default: VT) -> tuple[VT, VT]: ...

    @overload
    def atomic_get_set(self, key: KT, value_callback: Callable[[VT | _T], VT], default: VT | _T) -> tuple[VT | _T, VT]: ...

    def atomic_get_set(self, key: KT, value_callback: Callable[[Any], VT], default: Any = None) -> tuple[Any, VT]:
        """以原子方式用回调计算后的新值替换旧值。

        Returns:
            A tuple of the previous value and the new value.
        """
        with self.lock:
            val = self._dict.get(key, default)
            new_val = value_callback(val)
            self._dict[key] = new_val
            return val, new_val
