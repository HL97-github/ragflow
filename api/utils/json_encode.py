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
自定义 JSON 编解码（日期、枚举、带类型对象等）
================================================================================

【这个文件是干什么的？】
  扩展标准库 json：
    - CustomJSONEncoder：把 datetime / Enum / set / BaseType 子类等转成可 JSON 的值；
    - json_dumps / json_loads：包装 dumps/loads，可选输出 bytes、可选 with_type。
  BaseType 提供 to_dict / to_dict_with_type，方便把对象树编成字典。

【在项目中的角色】
  - `api/utils/api_utils.py` 里把 requests 的 json.dumps 换成 CustomJSONEncoder。
  - 与 `api/utils/__init__.py` 的 from_dict_hook 配合，可做「带类型往返」。

【几个初学者需要知道的概念】
  - json.JSONEncoder.default：遇到默认不能序列化的对象时会调用你覆盖的方法。
  - Enum.value：枚举成员真正写入 JSON 的通常是它的 value，而不是名字。
  - with_type=True：输出含 type/module/data，便于之后还原成类实例。

【谁调用它？】
  - API 响应序列化、第三方 HTTP 客户端、需要定制 JSON 的工具函数。
================================================================================
"""

import datetime
import json
from enum import Enum, IntEnum
from api.utils.common import string_to_bytes, bytes_to_string


class BaseType:
    """可序列化业务对象的基类：提供普通 dict 与「带类型」两种导出方式。"""

    def to_dict(self):
        """去掉字段名左侧下划线后做成扁平 dict（不递归处理嵌套对象类型信息）。"""
        return dict([(k.lstrip("_"), v) for k, v in self.__dict__.items()])

    def to_dict_with_type(self):
        """
        递归导出，每个节点带 ``type`` / ``data`` / ``module``，
        方便配合 object_hook 还原。
        """
        def _dict(obj):
            module = None
            if issubclass(obj.__class__, BaseType):
                data = {}
                for attr, v in obj.__dict__.items():
                    k = attr.lstrip("_")
                    data[k] = _dict(v)
                module = obj.__module__
            elif isinstance(obj, (list, tuple)):
                data = []
                for i, vv in enumerate(obj):
                    data.append(_dict(vv))
            elif isinstance(obj, dict):
                data = {}
                for _k, vv in obj.items():
                    data[_k] = _dict(vv)
            else:
                data = obj
            return {"type": obj.__class__.__name__,
                    "data": data, "module": module}

        return _dict(self)


class CustomJSONEncoder(json.JSONEncoder):
    """扩展默认编码器：日期时间、枚举、set、BaseType、type 类等。"""

    def __init__(self, **kwargs):
        # with_type 不是标准 json 参数，先弹出再交给父类，避免 TypeError
        self._with_type = kwargs.pop("with_type", False)
        super().__init__(**kwargs)

    def default(self, obj):
        if isinstance(obj, datetime.datetime):
            return obj.strftime('%Y-%m-%d %H:%M:%S')
        elif isinstance(obj, datetime.date):
            return obj.strftime('%Y-%m-%d')
        elif isinstance(obj, datetime.timedelta):
            return str(obj)
        elif issubclass(type(obj), Enum) or issubclass(type(obj), IntEnum):
            return obj.value
        elif isinstance(obj, set):
            return list(obj)
        elif issubclass(type(obj), BaseType):
            if not self._with_type:
                return obj.to_dict()
            else:
                return obj.to_dict_with_type()
        elif isinstance(obj, type):
            # 类对象本身：只写出类名字符串
            return obj.__name__
        else:
            return json.JSONEncoder.default(self, obj)


def json_dumps(src, byte=False, indent=None, with_type=False):
    """序列化为 JSON 字符串；byte=True 时再转成 utf-8 bytes。"""
    dest = json.dumps(
        src,
        indent=indent,
        cls=CustomJSONEncoder,
        with_type=with_type)
    if byte:
        dest = string_to_bytes(dest)
    return dest


def json_loads(src, object_hook=None, object_pairs_hook=None):
    """反序列化；若 src 是 bytes 则先解码成 str。"""
    if isinstance(src, bytes):
        src = bytes_to_string(src)
    return json.loads(src, object_hook=object_hook,
                      object_pairs_hook=object_pairs_hook)
