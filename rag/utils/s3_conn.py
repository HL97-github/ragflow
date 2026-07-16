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
  封装 `s3_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`RAGFlowS3`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import boto3
from botocore.exceptions import ClientError
from botocore.config import Config
import time
from io import BytesIO
from common.decorator import singleton
from common import settings


@singleton
class RAGFlowS3:
    """
    概述：
        封装类 `RAGFlowS3` 的相关职责。
    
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
        self.s3_config = settings.S3
        self.access_key = self.s3_config.get("access_key", None)
        self.secret_key = self.s3_config.get("secret_key", None)
        self.session_token = self.s3_config.get("session_token", None)
        self.region_name = self.s3_config.get("region_name", None)
        self.endpoint_url = self.s3_config.get("endpoint_url", None)
        self.signature_version = self.s3_config.get("signature_version", None)
        self.addressing_style = self.s3_config.get("addressing_style", None)
        self.bucket = self.s3_config.get("bucket", None)
        self.prefix_path = self.s3_config.get("prefix_path", None)
        self.__open__()

    @staticmethod
    def use_default_bucket(method):
        """
        概述：
            执行`RAGFlowS3.use_default_bucket`相关逻辑。
        
        参数：
        - `method`：参数 `method`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        def wrapper(self, bucket, *args, **kwargs):
            # 说明：If there is a 默认 bucket, 使用 the 默认 bucket。
            """
            概述：
                执行`RAGFlowS3.wrapper`相关逻辑。
            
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

            actual_bucket = self.bucket if self.bucket else bucket
            return method(self, actual_bucket, *args, **kwargs)

        return wrapper

    @staticmethod
    def use_prefix_path(method):
        """
        概述：
            执行`RAGFlowS3.use_prefix_path`相关逻辑。
        
        参数：
        - `method`：参数 `method`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        def wrapper(self, bucket, fnm, *args, **kwargs):
            # 说明：If the prefix path is 设置, 使用 the prefix path.。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # 说明：used as the file prefix. This is especially useful when you're using the 默认 bucket。
            """
            概述：
                执行`RAGFlowS3.wrapper`相关逻辑。
            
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

            if self.prefix_path:
                fnm = f"{self.prefix_path}/{bucket}/{fnm}"
            return method(self, bucket, fnm, *args, **kwargs)

        return wrapper

    def __open__(self):
        """
        概述：
            执行`RAGFlowS3.__open__`相关逻辑。
        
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
            s3_params = {}
            config_kwargs = {}
            # 说明：if not 设置 ak/sk, boto3 s3 client would try several ways to do the authentication。
            # 说明：这里给出外部文档链接，便于查阅底层接口约束。
            if self.access_key and self.secret_key:
                s3_params = {
                    "aws_access_key_id": self.access_key,
                    "aws_secret_access_key": self.secret_key,
                    "aws_session_token": self.session_token,
                }
            if self.region_name:
                s3_params["region_name"] = self.region_name
            if self.endpoint_url:
                s3_params["endpoint_url"] = self.endpoint_url

            # 说明：Configure signature_version and addressing_style through Config object。
            if self.signature_version:
                config_kwargs["signature_version"] = self.signature_version
            if self.addressing_style:
                config_kwargs["s3"] = {"addressing_style": self.addressing_style}

            if config_kwargs:
                s3_params["config"] = Config(**config_kwargs)

            self.conn = [boto3.client("s3", **s3_params)]
        except Exception:
            logging.exception(f"Fail to connect at region {self.region_name} or endpoint {self.endpoint_url}")

    def __close__(self):
        """
        概述：
            执行`RAGFlowS3.__close__`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        del self.conn[0]
        self.conn = None

    @use_default_bucket
    def bucket_exists(self, bucket, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.bucket_exists`相关逻辑。
        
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

        try:
            logging.debug(f"head_bucket bucketname {bucket}")
            self.conn[0].head_bucket(Bucket=bucket)
            exists = True
        except ClientError:
            logging.exception(f"head_bucket error {bucket}")
            exists = False
        return exists

    def health(self):
        """
        概述：
            执行`RAGFlowS3.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        bucket = self.bucket
        fnm = "txtxtxtxt1"
        fnm, binary = f"{self.prefix_path}/{fnm}" if self.prefix_path else fnm, b"_t@@@1"
        if not self.bucket_exists(bucket):
            self.conn[0].create_bucket(Bucket=bucket)
            logging.debug(f"create bucket {bucket} ********")

        r = self.conn[0].upload_fileobj(BytesIO(binary), bucket, fnm)
        return r

    def get_properties(self, bucket, key):
        """
        概述：
            获取`RAGFlowS3.get_properties`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return {}

    def list(self, bucket, dir, recursive=True):
        """
        概述：
            执行`RAGFlowS3.list`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `dir`：参数 `dir`，含义以当前调用链约定为准。
        - `recursive`：参数 `recursive`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return []

    @use_prefix_path
    @use_default_bucket
    def put(self, bucket, fnm, binary, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.put`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `binary`：参数 `binary`，含义以当前调用链约定为准。
        - `args`：参数 `args`，含义以当前调用链约定为准。
        - `kwargs`：参数 `kwargs`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        logging.debug(f"bucket name {bucket}; filename :{fnm}:")
        for _ in range(1):
            try:
                if not self.bucket_exists(bucket):
                    self.conn[0].create_bucket(Bucket=bucket)
                    logging.info(f"create bucket {bucket} ********")
                r = self.conn[0].upload_fileobj(BytesIO(binary), bucket, fnm)

                return r
            except Exception:
                logging.exception(f"Fail put {bucket}/{fnm}")
                self.__open__()
                time.sleep(1)

    @use_prefix_path
    @use_default_bucket
    def rm(self, bucket, fnm, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.rm`相关逻辑。
        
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

        try:
            self.conn[0].delete_object(Bucket=bucket, Key=fnm)
        except Exception:
            logging.exception(f"Fail rm {bucket}/{fnm}")

    @use_prefix_path
    @use_default_bucket
    def get(self, bucket, fnm, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.get`相关逻辑。
        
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

        for _ in range(1):
            try:
                r = self.conn[0].get_object(Bucket=bucket, Key=fnm)
                object_data = r["Body"].read()
                return object_data
            except Exception:
                logging.exception(f"fail get {bucket}/{fnm}")
                self.__open__()
                time.sleep(1)
        return None

    @use_prefix_path
    @use_default_bucket
    def obj_exist(self, bucket, fnm, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.obj_exist`相关逻辑。
        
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

        try:
            if self.conn[0].head_object(Bucket=bucket, Key=fnm):
                return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            else:
                raise

    @use_prefix_path
    @use_default_bucket
    def get_presigned_url(self, bucket, fnm, expires, *args, **kwargs):
        """
        概述：
            获取`RAGFlowS3.get_presigned_url`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        - `expires`：参数 `expires`，含义以当前调用链约定为准。
        - `args`：参数 `args`，含义以当前调用链约定为准。
        - `kwargs`：参数 `kwargs`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for _ in range(10):
            try:
                r = self.conn[0].generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": fnm}, ExpiresIn=expires)

                return r
            except Exception:
                logging.exception(f"fail get url {bucket}/{fnm}")
                self.__open__()
                time.sleep(1)
        return None

    def _resolve_path(self, bucket, fnm):
        """
        概述：
            执行`RAGFlowS3._resolve_path`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        - `fnm`：参数 `fnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        actual_bucket = self.bucket if self.bucket else bucket
        actual_fnm = f"{self.prefix_path}/{bucket}/{fnm}" if self.prefix_path else fnm
        return actual_bucket, actual_fnm

    def copy(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`RAGFlowS3.copy`相关逻辑。
        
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
            actual_src_bucket, actual_src_path = self._resolve_path(src_bucket, src_path)
            actual_dest_bucket, actual_dest_path = self._resolve_path(dest_bucket, dest_path)
            copy_source = {"Bucket": actual_src_bucket, "Key": actual_src_path}
            self.conn[0].copy_object(
                CopySource=copy_source,
                Bucket=actual_dest_bucket,
                Key=actual_dest_path,
            )
            return True
        except Exception:
            logging.exception(f"Fail to copy {src_bucket}/{src_path} -> {dest_bucket}/{dest_path}")
            return False

    def move(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`RAGFlowS3.move`相关逻辑。
        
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
                actual_src_bucket, actual_src_path = self._resolve_path(src_bucket, src_path)
                try:
                    self.conn[0].delete_object(Bucket=actual_src_bucket, Key=actual_src_path)
                    return True
                except Exception:
                    logging.exception(f"Copied but failed to delete source: {src_bucket}/{src_path}")
                    return False
            else:
                logging.error(f"Copy failed, move aborted: {src_bucket}/{src_path}")
                return False
        except Exception:
            logging.exception(f"Fail to move {src_bucket}/{src_path} -> {dest_bucket}/{dest_path}")
            return False

    @use_default_bucket
    def rm_bucket(self, bucket, *args, **kwargs):
        """
        概述：
            执行`RAGFlowS3.rm_bucket`相关逻辑。
        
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

        for conn in self.conn:
            try:
                if not conn.bucket_exists(bucket):
                    continue
                for o in conn.list_objects_v2(Bucket=bucket):
                    conn.delete_object(bucket, o.object_name)
                conn.delete_bucket(Bucket=bucket)
                return
            except Exception as e:
                logging.error(f"Fail rm {bucket}: " + str(e))
