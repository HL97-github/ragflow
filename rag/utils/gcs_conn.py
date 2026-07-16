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
  封装 `gcs_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`RAGFlowGCS`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import time
import datetime
from io import BytesIO
from google.cloud import storage
from google.api_core.exceptions import NotFound
from common.decorator import singleton
from common import settings


@singleton
class RAGFlowGCS:
    """
    概述：
        封装类 `RAGFlowGCS` 的相关职责。
    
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

        self.client = None
        self.bucket_name = None
        self.__open__()

    def __open__(self):
        """
        概述：
            执行`RAGFlowGCS.__open__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            if self.client:
                self.client = None
        except Exception:
            pass

        try:
            self.client = storage.Client()
            self.bucket_name = settings.GCS["bucket"]
        except Exception:
            logging.exception("Fail to connect to GCS")

    def _get_blob_path(self, folder, filename):
        """
        概述：
            执行`RAGFlowGCS._get_blob_path`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `folder`：参数 `folder`，含义以当前调用链约定为准。
        - `filename`：参数 `filename`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if not folder:
            return filename
        return f"{folder}/{filename}"

    def health(self):
        """
        概述：
            执行`RAGFlowGCS.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        folder, fnm, binary = "ragflow-health", "health_check", b"_t@@@1"
        try:
            bucket_obj = self.client.bucket(self.bucket_name)
            if not bucket_obj.exists():
                logging.error(f"Health check failed: Main bucket '{self.bucket_name}' does not exist.")
                return False

            blob_path = self._get_blob_path(folder, fnm)
            blob = bucket_obj.blob(blob_path)
            blob.upload_from_file(BytesIO(binary), content_type="application/octet-stream")
            return True
        except Exception as e:
            logging.exception(f"Health check failed: {e}")
            return False

    def put(self, bucket, fnm, binary, tenant_id=None):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            执行`RAGFlowGCS.put`相关逻辑。
        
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

        for _ in range(3):
            try:
                bucket_obj = self.client.bucket(self.bucket_name)
                blob_path = self._get_blob_path(bucket, fnm)
                blob = bucket_obj.blob(blob_path)

                blob.upload_from_file(BytesIO(binary), content_type="application/octet-stream")
                return True
            except NotFound:
                logging.error(f"Fail to put: Main bucket {self.bucket_name} does not exist.")
                return False
            except Exception:
                logging.exception(f"Fail to put {bucket}/{fnm}:")
                self.__open__()
                time.sleep(1)
        return False

    def rm(self, bucket, fnm, tenant_id=None):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            执行`RAGFlowGCS.rm`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `tenant_id`：租户 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            bucket_obj = self.client.bucket(self.bucket_name)
            blob_path = self._get_blob_path(bucket, fnm)
            blob = bucket_obj.blob(blob_path)
            blob.delete()
        except NotFound:
            pass
        except Exception:
            logging.exception(f"Fail to remove {bucket}/{fnm}:")

    def get(self, bucket, filename, tenant_id=None):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            执行`RAGFlowGCS.get`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `filename`：参数 `filename`，含义以当前调用链约定为准。
        - `tenant_id`：租户 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(1):
            try:
                bucket_obj = self.client.bucket(self.bucket_name)
                blob_path = self._get_blob_path(bucket, filename)
                blob = bucket_obj.blob(blob_path)
                return blob.download_as_bytes()
            except NotFound:
                logging.warning(f"File not found {bucket}/{filename} in {self.bucket_name}")
                return None
            except Exception:
                logging.exception(f"Fail to get {bucket}/{filename}")
                self.__open__()
                time.sleep(1)
        return None

    def obj_exist(self, bucket, filename, tenant_id=None):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            执行`RAGFlowGCS.obj_exist`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `filename`：参数 `filename`，含义以当前调用链约定为准。
        - `tenant_id`：租户 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            bucket_obj = self.client.bucket(self.bucket_name)
            blob_path = self._get_blob_path(bucket, filename)
            blob = bucket_obj.blob(blob_path)
            return blob.exists()
        except Exception:
            logging.exception(f"obj_exist {bucket}/{filename} got exception")
            return False

    def bucket_exists(self, bucket):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            执行`RAGFlowGCS.bucket_exists`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            bucket_obj = self.client.bucket(self.bucket_name)
            return bucket_obj.exists()
        except Exception:
            logging.exception(f"bucket_exist check for {self.bucket_name} got exception")
            return False

    def get_presigned_url(self, bucket, fnm, expires, tenant_id=None):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            获取`RAGFlowGCS.get_presigned_url`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `expires`：参数 `expires`，含义以当前调用链约定为准。
        - `tenant_id`：租户 ID。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(10):
            try:
                bucket_obj = self.client.bucket(self.bucket_name)
                blob_path = self._get_blob_path(bucket, fnm)
                blob = bucket_obj.blob(blob_path)

                expiration = expires
                if isinstance(expires, int):
                    expiration = datetime.timedelta(seconds=expires)

                url = blob.generate_signed_url(version="v4", expiration=expiration, method="GET")
                return url
            except Exception:
                logging.exception(f"Fail to get_presigned {bucket}/{fnm}:")
                self.__open__()
                time.sleep(1)
        return None

    def remove_bucket(self, bucket):
        # 说明：这里强调参数名已统一为 ucket，以保持接口一致。
        """
        概述：
            移除`RAGFlowGCS.remove_bucket`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            bucket_obj = self.client.bucket(self.bucket_name)
            prefix = f"{bucket}/"

            blobs = list(self.client.list_blobs(self.bucket_name, prefix=prefix))

            if blobs:
                bucket_obj.delete_blobs(blobs)
        except Exception:
            logging.exception(f"Fail to remove virtual bucket (folder) {bucket}")

    def copy(self, src_bucket, src_path, dest_bucket, dest_path):
        # 说明：RENAMED PARAMETERS to match original interface。
        """
        概述：
            执行`RAGFlowGCS.copy`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `src_bucket`：参数 `src_bucket`，含义以当前调用链约定为准。
        - `src_path`：参数 `src_path`，含义以当前调用链约定为准。
        - `dest_bucket`：参数 `dest_bucket`，含义以当前调用链约定为准。
        - `dest_path`：参数 `dest_path`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            bucket_obj = self.client.bucket(self.bucket_name)

            src_blob_path = self._get_blob_path(src_bucket, src_path)
            dest_blob_path = self._get_blob_path(dest_bucket, dest_path)

            src_blob = bucket_obj.blob(src_blob_path)

            if not src_blob.exists():
                logging.error(f"Source object not found: {src_blob_path}")
                return False

            bucket_obj.copy_blob(src_blob, bucket_obj, dest_blob_path)
            return True

        except NotFound:
            logging.error(f"Copy failed: Main bucket {self.bucket_name} does not exist.")
            return False
        except Exception:
            logging.exception(f"Fail to copy {src_bucket}/{src_path} -> {dest_bucket}/{dest_path}")
            return False

    def move(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`RAGFlowGCS.move`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `src_bucket`：参数 `src_bucket`，含义以当前调用链约定为准。
        - `src_path`：参数 `src_path`，含义以当前调用链约定为准。
        - `dest_bucket`：参数 `dest_bucket`，含义以当前调用链约定为准。
        - `dest_path`：参数 `dest_path`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            if self.copy(src_bucket, src_path, dest_bucket, dest_path):
                self.rm(src_bucket, src_path)
                return True
            else:
                logging.error(f"Copy failed, move aborted: {src_bucket}/{src_path}")
                return False
        except Exception:
            logging.exception(f"Fail to move {src_bucket}/{src_path} -> {dest_bucket}/{dest_path}")
            return False
