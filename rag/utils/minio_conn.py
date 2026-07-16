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
  封装 `minio_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`_build_minio_http_client`、`RAGFlowMinio`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import ssl
import time
from minio import Minio
from minio.commonconfig import CopySource
from minio.error import S3Error, ServerError, InvalidResponseError
from io import BytesIO
import urllib3
from common.decorator import singleton
from common import settings


def _build_minio_http_client():
    """
    概述：
        执行`_build_minio_http_client`相关逻辑。
    
    参数：
    - 无显式参数。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    verify = settings.MINIO.get("verify", True)
    if verify is True or verify == "true" or verify == "1":
        return None
    return urllib3.PoolManager(cert_reqs=ssl.CERT_NONE)


@singleton
class RAGFlowMinio:
    """
    概述：
        封装类 `RAGFlowMinio` 的相关职责。
    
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
        # 使用`or None` to convert 空 字符串 to None, ensuring single-bucket。
        # 说明：mode is truly disabled when not 配置ured。
        self.bucket = settings.MINIO.get("bucket", None) or None
        self.prefix_path = settings.MINIO.get("prefix_path", None) or None
        self.__open__()

    @staticmethod
    def use_default_bucket(method):
        """
        概述：
            执行`RAGFlowMinio.use_default_bucket`相关逻辑。
        
        参数：
        - `method`：参数 `method`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        def wrapper(self, bucket, *args, **kwargs):
            # 说明：If there is a 默认 bucket, 使用 the 默认 bucket。
            # 说明：but preserve the original bucket identifier so it can be。
            # 说明：used as a path prefix inside the physical/default bucket.。
            """
            概述：
                执行`RAGFlowMinio.wrapper`相关逻辑。
            
            参数：
            - `self`：当前实例。
            - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
            - `args`：参数 `args`，含义以当前调用链约定为准。
            - `kwargs`：参数 `kwargs`，含义以当前调用链约定为准。
            
            返回：
                返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
            
            异常：
                透传底层实现抛出的异常，供调用方按原有控制流处理。
            """

            original_bucket = bucket
            actual_bucket = self.bucket if self.bucket else bucket
            if self.bucket:
                # pass original identifier forward for 使用 by 其他 decorators。
                kwargs["_orig_bucket"] = original_bucket
            return method(self, actual_bucket, *args, **kwargs)

        return wrapper

    @staticmethod
    def use_prefix_path(method):
        """
        概述：
            执行`RAGFlowMinio.use_prefix_path`相关逻辑。
        
        参数：
        - `method`：参数 `method`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        def wrapper(self, bucket, fnm, *args, **kwargs):
            # 说明：If a 默认 MINIO bucket is 配置ured, the use_default_bucket。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # 说明：Prefer that original identifier when constructing the 键 path so。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            """
            概述：
                执行`RAGFlowMinio.wrapper`相关逻辑。
            
            参数：
            - `self`：当前实例。
            - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
            - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
            - `args`：参数 `args`，含义以当前调用链约定为准。
            - `kwargs`：参数 `kwargs`，含义以当前调用链约定为准。
            
            返回：
                返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
            
            异常：
                透传底层实现抛出的异常，供调用方按原有控制流处理。
            """

            orig_bucket = kwargs.pop("_orig_bucket", None)

            if self.prefix_path:
                # 说明：If a prefix_path is 配置ured, include it and then the identifier。
                if orig_bucket:
                    fnm = f"{self.prefix_path}/{orig_bucket}/{fnm}"
                else:
                    fnm = f"{self.prefix_path}/{fnm}"
            else:
                # 说明：No prefix_path 配置ured. If orig_bucket 存在 and the。
                # 说明：physical bucket equals 配置ured 默认, 使用 orig_bucket as a path.。
                if orig_bucket and bucket == self.bucket:
                    fnm = f"{orig_bucket}/{fnm}"

            return method(self, bucket, fnm, *args, **kwargs)

        return wrapper

    def __open__(self):
        """
        概述：
            执行`RAGFlowMinio.__open__`相关逻辑。
        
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
            secure = settings.MINIO.get("secure", False)
            if isinstance(secure, str):
                secure = secure.lower() in ("true", "1", "yes")
            http_client = _build_minio_http_client()
            self.conn = Minio(
                settings.MINIO["host"],
                access_key=settings.MINIO["user"],
                secret_key=settings.MINIO["password"],
                secure=secure,
                region=settings.MINIO.get("region", None) or None,
                http_client=http_client,
            )
        except Exception:
            logging.exception("Fail to connect %s " % settings.MINIO["host"])

    def __close__(self):
        """
        概述：
            执行`RAGFlowMinio.__close__`相关逻辑。
        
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
            执行`RAGFlowMinio.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        try:
            if self.bucket:
                # Single-bucket mode: 检查 bucket 存在 only (no side effects)
                exists = self.conn.bucket_exists(self.bucket)

                # 说明：Historical:。
                # 说明：- Previously wrote "_health_check" to verify write permissions。
                # 说明：- Previously auto-created bucket if 缺失。

                return exists
            else:
                # 说明：Multi-bucket mode: verify MinIO 服务 connectivity。
                self.conn.list_buckets()
                return True
        except (S3Error, ServerError, InvalidResponseError):
            return False
        except Exception as e:
            logging.warning(f"Unexpected error in MinIO health check: {e}")
            return False

    @use_default_bucket
    @use_prefix_path
    def put(self, bucket, fnm, binary, tenant_id=None):
        """
        概述：
            执行`RAGFlowMinio.put`相关逻辑。
        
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
                # 说明：Note: bucket must already exist - we don't have permission to 创建 buckets。
                if not self.bucket and not self.conn.bucket_exists(bucket):
                    self.conn.make_bucket(bucket)

                r = self.conn.put_object(bucket, fnm, BytesIO(binary), len(binary))
                return r
            except Exception:
                logging.exception(f"Fail to put {bucket}/{fnm}:")
                self.__open__()
                time.sleep(1)

    @use_default_bucket
    @use_prefix_path
    def rm(self, bucket, fnm, tenant_id=None):
        """
        概述：
            执行`RAGFlowMinio.rm`相关逻辑。
        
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
            self.conn.remove_object(bucket, fnm)
        except Exception:
            logging.exception(f"Fail to remove {bucket}/{fnm}:")

    @use_default_bucket
    @use_prefix_path
    def get(self, bucket, filename, tenant_id=None):
        """
        概述：
            执行`RAGFlowMinio.get`相关逻辑。
        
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
                r = self.conn.get_object(bucket, filename)
                return r.read()
            except Exception:
                logging.exception(f"Fail to get {bucket}/{filename}")
                self.__open__()
                time.sleep(1)
        return

    @use_default_bucket
    @use_prefix_path
    def obj_exist(self, bucket, filename, tenant_id=None):
        """
        概述：
            执行`RAGFlowMinio.obj_exist`相关逻辑。
        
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
            if not self.conn.bucket_exists(bucket):
                return False
            if self.conn.stat_object(bucket, filename):
                return True
            else:
                return False
        except S3Error as e:
            if e.code in ["NoSuchKey", "NoSuchBucket", "ResourceNotFound"]:
                return False
        except Exception:
            logging.exception(f"obj_exist {bucket}/{filename} got exception")
            return False

    @use_default_bucket
    def bucket_exists(self, bucket):
        """
        概述：
            执行`RAGFlowMinio.bucket_exists`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        try:
            if not self.conn.bucket_exists(bucket):
                return False
            else:
                return True
        except S3Error as e:
            if e.code in ["NoSuchKey", "NoSuchBucket", "ResourceNotFound"]:
                return False
        except Exception:
            logging.exception(f"bucket_exist {bucket} got exception")
            return False

    @use_default_bucket
    @use_prefix_path
    def get_presigned_url(self, bucket, fnm, expires, tenant_id=None):
        """
        概述：
            获取`RAGFlowMinio.get_presigned_url`相关逻辑。
        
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
                return self.conn.get_presigned_url("GET", bucket, fnm, expires)
            except Exception:
                logging.exception(f"Fail to get_presigned {bucket}/{fnm}:")
                self.__open__()
                time.sleep(1)
        return

    @use_default_bucket
    def remove_bucket(self, bucket, **kwargs):
        """
        概述：
            移除`RAGFlowMinio.remove_bucket`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `kwargs`：参数 `kwargs`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        orig_bucket = kwargs.pop("_orig_bucket", None)
        try:
            if self.bucket:
                # 说明：单个 bucket mode: remove objects with prefix。
                prefix = ""
                if self.prefix_path:
                    prefix = f"{self.prefix_path}/"
                if orig_bucket:
                    prefix += f"{orig_bucket}/"

                # 说明：列表 objects with prefix。
                objects_to_delete = self.conn.list_objects(bucket, prefix=prefix, recursive=True)
                for obj in objects_to_delete:
                    self.conn.remove_object(bucket, obj.object_name)
                # 说明：Do NOT remove the physical bucket。
            else:
                if self.conn.bucket_exists(bucket):
                    objects_to_delete = self.conn.list_objects(bucket, recursive=True)
                    for obj in objects_to_delete:
                        self.conn.remove_object(bucket, obj.object_name)
                    self.conn.remove_bucket(bucket)
        except Exception:
            logging.exception(f"Fail to remove bucket {bucket}")

    def _resolve_bucket_and_path(self, bucket, fnm):
        """
        概述：
            执行`RAGFlowMinio._resolve_bucket_and_path`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if self.bucket:
            if self.prefix_path:
                fnm = f"{self.prefix_path}/{bucket}/{fnm}"
            else:
                fnm = f"{bucket}/{fnm}"
            bucket = self.bucket
        elif self.prefix_path:
            fnm = f"{self.prefix_path}/{fnm}"
        return bucket, fnm

    def copy(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`RAGFlowMinio.copy`相关逻辑。
        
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
            src_bucket, src_path = self._resolve_bucket_and_path(src_bucket, src_path)
            dest_bucket, dest_path = self._resolve_bucket_and_path(dest_bucket, dest_path)

            if not self.conn.bucket_exists(dest_bucket):
                self.conn.make_bucket(dest_bucket)

            try:
                self.conn.stat_object(src_bucket, src_path)
            except Exception as e:
                logging.exception(f"Source object not found: {src_bucket}/{src_path}, {e}")
                return False

            self.conn.copy_object(
                dest_bucket,
                dest_path,
                CopySource(src_bucket, src_path),
            )
            return True

        except Exception:
            logging.exception(f"Fail to copy {src_bucket}/{src_path} -> {dest_bucket}/{dest_path}")
            return False

    def move(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`RAGFlowMinio.move`相关逻辑。
        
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
