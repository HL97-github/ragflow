#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  封装 `azure_spn_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`RAGFlowAzureSpnBlob`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import os
import time
from common.decorator import singleton
from azure.identity import ClientSecretCredential, AzureAuthorityHosts
from azure.storage.filedatalake import FileSystemClient
from common import settings

_CLOUD_AUTHORITY_MAP = {
    "public": AzureAuthorityHosts.AZURE_PUBLIC_CLOUD,
    "china": AzureAuthorityHosts.AZURE_CHINA,
    "government": AzureAuthorityHosts.AZURE_GOVERNMENT,
    "germany": AzureAuthorityHosts.AZURE_GERMANY,
}


@singleton
class RAGFlowAzureSpnBlob:
    """
    概述：
        封装类 `RAGFlowAzureSpnBlob` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.conn = None
        self.account_url = os.getenv("ACCOUNT_URL", settings.AZURE["account_url"])
        self.client_id = os.getenv("CLIENT_ID", settings.AZURE["client_id"])
        self.secret = os.getenv("SECRET", settings.AZURE["secret"])
        self.tenant_id = os.getenv("TENANT_ID", settings.AZURE["tenant_id"])
        self.container_name = os.getenv("CONTAINER_NAME", settings.AZURE["container_name"])
        self.cloud = os.getenv("AZURE_CLOUD", settings.AZURE.get("cloud", "public")).lower()
        self.__open__()

    def __open__(self):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.__open__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            if self.conn:
                self.__close__()
        except Exception:
            pass

        try:
            authority = _CLOUD_AUTHORITY_MAP.get(self.cloud, AzureAuthorityHosts.AZURE_PUBLIC_CLOUD)
            credentials = ClientSecretCredential(tenant_id=self.tenant_id, client_id=self.client_id, client_secret=self.secret, authority=authority)
            self.conn = FileSystemClient(account_url=self.account_url, file_system_name=self.container_name, credential=credentials)
        except Exception:
            logging.exception("Fail to connect %s" % self.account_url)

    def __close__(self):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.__close__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        del self.conn
        self.conn = None

    def health(self):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        _bucket, fnm, binary = "txtxtxtxt1", "txtxtxtxt1", b"_t@@@1"
        f = self.conn.create_file(f"{_bucket}/{fnm}")
        f.append_data(binary, offset=0, length=len(binary))
        return f.flush_data(len(binary))

    def put(self, bucket, fnm, binary, tenant_id=None):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.put`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `binary`：参数 `binary`，含义以当前调用链约定为准。
        - `tenant_id`：租户 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        blob = f"{bucket}/{fnm}"
        for _ in range(3):
            try:
                f = self.conn.create_file(f"{blob}")
                f.append_data(binary, offset=0, length=len(binary))
                return f.flush_data(len(binary))
            except Exception:
                logging.exception(f"Fail put {blob}")
                self.__open__()
                time.sleep(1)
                return None
        return None

    def rm(self, bucket, fnm):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.rm`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        blob = f"{bucket}/{fnm}"
        try:
            self.conn.delete_file(f"{blob}")
        except Exception:
            logging.exception(f"Fail rm {blob}")

    def get(self, bucket, fnm):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.get`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        blob = f"{bucket}/{fnm}"
        for _ in range(1):
            try:
                client = self.conn.get_file_client(f"{blob}")
                r = client.download_file()
                return r.read()
            except Exception:
                logging.exception(f"fail get {blob}")
                self.__open__()
                time.sleep(1)
        return None

    def obj_exist(self, bucket, fnm):
        """
        概述：
            执行`RAGFlowAzureSpnBlob.obj_exist`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        blob = f"{bucket}/{fnm}"
        try:
            client = self.conn.get_blob_client(f"{blob}")
            return client.exists()
        except Exception:
            logging.exception(f"Fail put {blob}")
        return False

    def get_presigned_url(self, bucket, fnm, expires):
        """
        概述：
            获取`RAGFlowAzureSpnBlob.get_presigned_url`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `expires`：参数 `expires`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        f_path = f"{bucket}/{fnm}"
        for _ in range(10):
            try:
                return self.conn.get_presigned_url("GET", bucket, f_path, expires)
            except Exception:
                logging.exception(f"fail get {bucket}/{fnm}")
                self.__open__()
                time.sleep(1)
        return None
