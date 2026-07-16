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
提供 SDK 资源对象的基础能力，负责把接口返回字典映射为属性，并代理常见 HTTP 方法
================================================================================

【这个文件是干什么的？】
    提供 SDK 资源对象的基础能力，负责把接口返回字典映射为属性，并代理常见 HTTP 方法。

    定义 `Base` 基类，供数据集、文档、分块、会话等资源类型继承使用。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    子类先补充默认属性，再调用 `super().__init__(rag, res_dict)` 完成字段填充与请求能力注入。

    `to_json()` 只序列化非可调用属性，并会递归处理嵌套的 `Base` 对象。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""


class Base:
    """SDK 资源对象的基础父类。"""

    def __init__(self, rag, res_dict):
        """初始化基础对象，并根据响应字典填充实例属性。"""
        self.rag = rag
        self._update_from_dict(rag, res_dict)

    def _update_from_dict(self, rag, res_dict):
        """将字典中的字段递归写入当前对象。"""
        for k, v in res_dict.items():
            if isinstance(v, dict):
                self.__dict__[k] = Base(rag, v)
            else:
                self.__dict__[k] = v

    def to_json(self):
        """将当前对象转换为可序列化字典。"""
        pr = {}
        for name in dir(self):
            value = getattr(self, name)
            if not name.startswith("__") and not callable(value) and name != "rag":
                if isinstance(value, Base):
                    pr[name] = value.to_json()
                else:
                    pr[name] = value
        return pr

    def post(self, path, json=None, stream=False, files=None):
        """代理调用上层客户端的 POST 方法。"""
        res = self.rag.post(path, json, stream=stream, files=files)
        return res

    def get(self, path, params=None):
        """代理调用上层客户端的 GET 方法。"""
        res = self.rag.get(path, params)
        return res

    def rm(self, path, json):
        """代理调用上层客户端的 DELETE 方法。"""
        res = self.rag.delete(path, json)
        return res

    def put(self, path, json):
        """代理调用上层客户端的 PUT 方法。"""
        res = self.rag.put(path, json)
        return res

    def patch(self, path, json):
        """代理调用上层客户端的 PATCH 方法。"""
        res = self.rag.patch(path, json)
        return res

    def __str__(self):
        """返回对象的字典化字符串表示。"""
        return str(self.to_json())
