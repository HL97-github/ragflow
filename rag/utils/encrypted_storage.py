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
  说明 `encrypted_storage` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`EncryptedStorageWrapper`、`create_encrypted_storage`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
from common.crypto_utils import CryptoUtil


# from common.decorator import singleton


class EncryptedStorageWrapper:
    """
    概述：
        封装类 `EncryptedStorageWrapper` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self, storage_impl, algorithm="aes-256-cbc", key=None, iv=None):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `storage_impl`：参数 `storage_impl`，含义以当前调用链约定为准。
        - `algorithm`：参数 `algorithm`，含义以当前调用链约定为准。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `iv`：参数 `iv`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self.storage_impl = storage_impl
        self.crypto = CryptoUtil(algorithm=algorithm, key=key, iv=iv)
        self.encryption_enabled = True

        # 检查存储实现是否具备所需方法。
        # 后续可考虑抽象统一的存储基类，以显式保证这些方法存在。
        required_methods = ["put", "get", "rm", "obj_exist", "health"]
        for method in required_methods:
            if not hasattr(storage_impl, method):
                raise AttributeError(f"Storage implementation missing required method: {method}")

        logging.info(f"EncryptedStorageWrapper initialized with algorithm: {algorithm}")

    def put(self, bucket, fnm, binary, tenant_id=None):
        """
        概述：
            执行`EncryptedStorageWrapper.put`相关逻辑。
        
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
        if not self.encryption_enabled:
            return self.storage_impl.put(bucket, fnm, binary, tenant_id)

        try:
            encrypted_binary = self.crypto.encrypt(binary)

            return self.storage_impl.put(bucket, fnm, encrypted_binary, tenant_id)
        except Exception as e:
            logging.exception(f"Failed to encrypt and store data: {bucket}/{fnm}, error: {str(e)}")
            raise

    def get(self, bucket, fnm, tenant_id=None):
        """
        概述：
            执行`EncryptedStorageWrapper.get`相关逻辑。
        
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
            # 获取加密数据。
            encrypted_binary = self.storage_impl.get(bucket, fnm, tenant_id)

            if encrypted_binary is None:
                return None

            if not self.encryption_enabled:
                return encrypted_binary

            # 解密数据。
            decrypted_binary = self.crypto.decrypt(encrypted_binary)
            return decrypted_binary

        except Exception as e:
            logging.exception(f"Failed to get and decrypt data: {bucket}/{fnm}, error: {str(e)}")
            raise

    def rm(self, bucket, fnm, tenant_id=None):
        """
        概述：
            执行`EncryptedStorageWrapper.rm`相关逻辑。
        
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
        return self.storage_impl.rm(bucket, fnm, tenant_id)

    def obj_exist(self, bucket, fnm, tenant_id=None):
        """
        概述：
            执行`EncryptedStorageWrapper.obj_exist`相关逻辑。
        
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
        return self.storage_impl.obj_exist(bucket, fnm, tenant_id)

    def health(self):
        """
        概述：
            执行`EncryptedStorageWrapper.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return self.storage_impl.health()

    def bucket_exists(self, bucket):
        """
        概述：
            执行`EncryptedStorageWrapper.bucket_exists`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if hasattr(self.storage_impl, "bucket_exists"):
            return self.storage_impl.bucket_exists(bucket)
        return False

    def get_presigned_url(self, bucket, fnm, expires, tenant_id=None):
        """
        概述：
            获取`EncryptedStorageWrapper.get_presigned_url`相关逻辑。
        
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
        if hasattr(self.storage_impl, "get_presigned_url"):
            return self.storage_impl.get_presigned_url(bucket, fnm, expires, tenant_id)
        return None

    def scan(self, bucket, fnm, tenant_id=None):
        """
        概述：
            执行`EncryptedStorageWrapper.scan`相关逻辑。
        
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
        if hasattr(self.storage_impl, "scan"):
            return self.storage_impl.scan(bucket, fnm, tenant_id)
        return None

    def copy(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`EncryptedStorageWrapper.copy`相关逻辑。
        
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
        if hasattr(self.storage_impl, "copy"):
            return self.storage_impl.copy(src_bucket, src_path, dest_bucket, dest_path)
        return False

    def move(self, src_bucket, src_path, dest_bucket, dest_path):
        """
        概述：
            执行`EncryptedStorageWrapper.move`相关逻辑。
        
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
        if hasattr(self.storage_impl, "move"):
            return self.storage_impl.move(src_bucket, src_path, dest_bucket, dest_path)
        return False

    def remove_bucket(self, bucket):
        """
        概述：
            移除`EncryptedStorageWrapper.remove_bucket`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `bucket`：参数 `bucket`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if hasattr(self.storage_impl, "remove_bucket"):
            return self.storage_impl.remove_bucket(bucket)
        return False

    def enable_encryption(self):
        """
        概述：
            执行`EncryptedStorageWrapper.enable_encryption`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self.encryption_enabled = True
        logging.info("Encryption enabled")

    def disable_encryption(self):
        """
        概述：
            执行`EncryptedStorageWrapper.disable_encryption`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self.encryption_enabled = False
        logging.info("Encryption disabled")


# 创建单例包装函数。
def create_encrypted_storage(storage_impl, algorithm=None, key=None, encryption_enabled=True):
    """
    概述：
        创建`create_encrypted_storage`相关逻辑。
    
    参数：
    - `storage_impl`：参数 `storage_impl`，含义以当前调用链约定为准。
    - `algorithm`：参数 `algorithm`，含义以当前调用链约定为准。
    - `key`：参数 `key`，含义以当前调用链约定为准。
    - `encryption_enabled`：参数 `encryption_enabled`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    wrapper = EncryptedStorageWrapper(storage_impl, algorithm=algorithm, key=key)

    wrapper.encryption_enabled = encryption_enabled

    if encryption_enabled:
        logging.info("Encryption enabled in storage wrapper")
    else:
        logging.info("Encryption disabled in storage wrapper")

    return wrapper
