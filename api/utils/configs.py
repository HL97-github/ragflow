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
安全的 pickle + Base64 序列化（仅允许白名单模块）
================================================================================

【这个文件是干什么的？】
  把任意 Python 对象「序列化 → Base64」，以及反向还原。
  反序列化时不用裸 `pickle.loads`，而是用 RestrictedUnpickler，只允许
  numpy / rag_flow 等白名单模块的类，降低任意代码执行风险。

【在项目中的角色】
  - 需要把配置对象、中间结构存进文本字段或缓存时使用。
  - 「安全反序列化」是重点：pickle 本身可以执行恶意构造的类，必须限制。

【几个初学者需要知道的概念】
  - pickle：Python 对象 ↔ 二进制字节的标准序列化；不可信数据上很危险。
  - Unpickler.find_class：反序列化时解析「要用哪个类」的钩子，可在此拦截。
  - Base64：把二进制变成文本，方便放进 JSON/数据库字符串字段。

【谁调用它？】
  - 需要持久化复杂 Python 对象（且信任写入方）的业务代码。
================================================================================
"""

import io
import base64
import pickle
from api.utils.common import bytes_to_string, string_to_bytes

# 允许反序列化还原的模块名顶层白名单（只看 module.split('.')[0]）
safe_module = {
    'numpy',
    'rag_flow'
}


class RestrictedUnpickler(pickle.Unpickler):
    """只允许从白名单模块还原全局类，其它一律抛 UnpicklingError。"""

    def find_class(self, module, name):
        import importlib
        if module.split('.')[0] in safe_module:
            _module = importlib.import_module(module)
            return getattr(_module, name)
        # Forbid everything else.
        raise pickle.UnpicklingError("global '%s.%s' is forbidden" %
                                     (module, name))


def restricted_loads(src):
    """类似 pickle.loads()，但走 RestrictedUnpickler。"""
    return RestrictedUnpickler(io.BytesIO(src)).load()


def serialize_b64(src, to_str=False):
    """
    先 pickle.dumps，再 Base64 编码。

    参数:
        src: 任意可 pickle 的对象。
        to_str: True 时返回 str，否则返回 bytes。
    """
    dest = base64.b64encode(pickle.dumps(src))
    if not to_str:
        return dest
    else:
        return bytes_to_string(dest)


def deserialize_b64(src):
    """Base64 解码后走受限 pickle 还原对象；src 可以是 str 或 bytes。"""
    src = base64.b64decode(
        string_to_bytes(src) if isinstance(
            src, str) else src)
    return restricted_loads(src)
