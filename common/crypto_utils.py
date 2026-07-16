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
加密工具（AES / SM4 统一封装）
================================================================================

【这个文件是干什么的？】
  提供若干对称加密算法的统一封装，包括 AES-128-CBC、AES-256-CBC、SM4-CBC，
  并通过 `CryptoUtil` 暴露工厂式使用方式。

【在项目中的角色】
  - 供存储加密、敏感信息保护等场景复用。
  - 把“密钥规范化、IV 处理、PKCS7 填充、魔数头判断”等公共细节集中起来。

【几个初学者需要知道的概念】
  - 对称加密是“加密和解密使用同一把密钥”的加密方式。
  - CBC 模式需要 IV（初始化向量），否则相同明文块会暴露模式特征。
  - `RAGF` 魔数头用于判断一段数据是否已经被本模块加密过。

【谁调用它？】
  - 加密存储、敏感配置保护、以及需要统一加解密接口的通用基础设施。
================================================================================
"""

import os

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


class BaseCrypto:
    """加密算法基类，封装密钥规范化、填充与通用加解密模板。"""

    # 用于识别“这段数据是否经过本模块加密”的魔数头。
    ENCRYPTED_MAGIC = b"RAGF"

    def __init__(self, key, iv=None, block_size=16, key_length=32, iv_length=16):
        """
        初始化加密算法。

        参数:
            key: 加密密钥
            iv: 初始化向量；若为空则加密时自动生成
            block_size: 分组大小
            key_length: 目标密钥长度
            iv_length: 初始化向量长度
        """
        self.block_size = block_size
        self.key_length = key_length
        self.iv_length = iv_length

        # 先把输入密钥规整到算法需要的长度。
        self.key = self._normalize_key(key)
        self.iv = iv

    def _normalize_key(self, key):
        """把密钥通过 PBKDF2 推导成固定长度。"""
        if isinstance(key, str):
            key = key.encode("utf-8")

        # 通过 PBKDF2 进行密钥派生，确保得到算法要求的固定长度密钥。
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=self.key_length,
            salt=b"ragflow_crypto_salt",  # 固定盐值，保证同一输入密钥派生结果稳定。
            iterations=100000,
            backend=default_backend(),
        )

        return kdf.derive(key)

    def encrypt(self, data):
        """
        加密数据（模板方法）。

        参数:
            data: 待加密的字节串

        返回:
            字节串，格式为：magic_header + iv + encrypted_data
        """
        # 没有显式传入 IV 时，每次随机生成，避免相同明文重复产生同样密文前缀。
        iv = os.urandom(self.iv_length) if not self.iv else self.iv

        # 先做 PKCS7 填充，让明文长度对齐分组大小。
        padder = padding.PKCS7(self.block_size * 8).padder()
        padded_data = padder.update(data) + padder.finalize()

        # 具体加密步骤交给子类实现。
        ciphertext = self._encrypt(padded_data, iv)

        # 返回格式：魔数头 + IV + 密文。
        return self.ENCRYPTED_MAGIC + iv + ciphertext

    def decrypt(self, encrypted_data):
        """
        解密数据（模板方法）。

        参数:
            encrypted_data: 待解密字节串

        返回:
            解密后的原始字节串
        """
        # 不是本模块加过密的数据，直接原样返回，便于兼容“明文 / 密文混存”场景。
        if not encrypted_data.startswith(self.ENCRYPTED_MAGIC):
            return encrypted_data

        # 去掉魔数头，再拆出 IV 和真正密文。
        encrypted_data = encrypted_data[len(self.ENCRYPTED_MAGIC) :]
        iv = encrypted_data[: self.iv_length]
        ciphertext = encrypted_data[self.iv_length :]

        # 具体解密步骤交给子类实现。
        padded_data = self._decrypt(ciphertext, iv)

        # 解密后去掉 PKCS7 填充。
        unpadder = padding.PKCS7(self.block_size * 8).unpadder()
        data = unpadder.update(padded_data) + unpadder.finalize()

        return data

    def _encrypt(self, padded_data, iv):
        """
        使用具体算法加密已填充数据。

        参数:
            padded_data: 已填充好的待加密数据
            iv: 初始化向量
        """
        raise NotImplementedError("_encrypt method must be implemented by subclass")

    def _decrypt(self, ciphertext, iv):
        """
        使用具体算法解密密文。

        参数:
            ciphertext: 密文字节串
            iv: 初始化向量
        """
        raise NotImplementedError("_decrypt method must be implemented by subclass")


class AESCrypto(BaseCrypto):
    """AES 系列算法的公共基类。"""

    def __init__(self, key, iv=None, key_length=32):
        """
        初始化 AES 加密器。

        参数:
            key: 加密密钥
            iv: 初始化向量；若为空则加密时自动生成
            key_length: 密钥长度（16 对应 AES-128，32 对应 AES-256）
        """
        super().__init__(key, iv, block_size=16, key_length=key_length, iv_length=16)

    def _encrypt(self, padded_data, iv):
        """AES 加密实现。"""
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        encryptor = cipher.encryptor()
        return encryptor.update(padded_data) + encryptor.finalize()

    def _decrypt(self, ciphertext, iv):
        """AES 解密实现。"""
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=default_backend())
        decryptor = cipher.decryptor()
        return decryptor.update(ciphertext) + decryptor.finalize()


class AES128CBC(AESCrypto):
    """AES-128-CBC 加密算法。"""

    def __init__(self, key, iv=None):
        """初始化 AES-128-CBC。"""
        super().__init__(key, iv, key_length=16)


class AES256CBC(AESCrypto):
    """AES-256-CBC 加密算法。"""

    def __init__(self, key, iv=None):
        """初始化 AES-256-CBC。"""
        super().__init__(key, iv, key_length=32)


class SM4CBC(BaseCrypto):
    """基于 `cryptography` 库实现的 SM4-CBC，加解密性能更稳定。"""

    def __init__(self, key, iv=None):
        """初始化 SM4-CBC。"""
        super().__init__(key, iv, block_size=16, key_length=16, iv_length=16)

    def _encrypt(self, padded_data, iv):
        """SM4 加密实现。"""
        cipher = Cipher(algorithms.SM4(self.key), modes.CBC(iv), backend=default_backend())
        encryptor = cipher.encryptor()
        return encryptor.update(padded_data) + encryptor.finalize()

    def _decrypt(self, ciphertext, iv):
        """SM4 解密实现。"""
        cipher = Cipher(algorithms.SM4(self.key), modes.CBC(iv), backend=default_backend())
        decryptor = cipher.decryptor()
        return decryptor.update(ciphertext) + decryptor.finalize()


class CryptoUtil:
    """加密工具门面类，通过工厂模式创建具体算法实例。"""

    # 支持的算法名到实现类映射。
    SUPPORTED_ALGORITHMS = {"aes-128-cbc": AES128CBC, "aes-256-cbc": AES256CBC, "sm4-cbc": SM4CBC}

    def __init__(self, algorithm="aes-256-cbc", key=None, iv=None):
        """
        初始化加密工具。

        参数:
            algorithm: 算法名，默认 `aes-256-cbc`
            key: 加密密钥
            iv: 初始化向量；若为空则加密时自动生成
        """
        if algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        if not key:
            raise ValueError("Encryption key not provided and RAGFLOW_CRYPTO_KEY environment variable not set")

        # 根据算法名创建具体加密器。
        self.algorithm_name = algorithm
        self.crypto = self.SUPPORTED_ALGORITHMS[algorithm](key=key, iv=iv)

    def encrypt(self, data):
        """加密字节串。"""
        encrypted = self.crypto.encrypt(data)
        return encrypted

    def decrypt(self, encrypted_data):
        """解密字节串。"""
        decrypted = self.crypto.decrypt(encrypted_data)
        return decrypted


# 下面是本地手工测试代码，方便直接运行本文件验证加解密结果。
if __name__ == "__main__":
    # 测试 AES 加密。
    crypto = CryptoUtil(algorithm="aes-256-cbc", key="test_key_123456")
    test_data = b"Hello, RAGFlow! This is a test for encryption."

    encrypted = crypto.encrypt(test_data)
    decrypted = crypto.decrypt(encrypted)

    print("AES Test:")
    print(f"Original: {test_data}")
    print(f"Encrypted: {encrypted}")
    print(f"Decrypted: {decrypted}")
    print(f"Success: {test_data == decrypted}")
    print()

    # 测试 SM4 加密。
    try:
        crypto_sm4 = CryptoUtil(algorithm="sm4-cbc", key="test_key_123456")
        encrypted_sm4 = crypto_sm4.encrypt(test_data)
        decrypted_sm4 = crypto_sm4.decrypt(encrypted_sm4)

        print("SM4 Test:")
        print(f"Original: {test_data}")
        print(f"Encrypted: {encrypted_sm4}")
        print(f"Decrypted: {decrypted_sm4}")
        print(f"Success: {test_data == decrypted_sm4}")
    except Exception as e:
        print(f"SM4 Test Failed: {e}")
        import traceback

        traceback.print_exc()

    # 直接测试具体算法类。
    print("\nDirect Algorithm Class Test:")

    # 测试 AES-128-CBC。
    aes128 = AES128CBC(key="test_key_123456")
    encrypted_aes128 = aes128.encrypt(test_data)
    decrypted_aes128 = aes128.decrypt(encrypted_aes128)
    print(f"AES-128-CBC test: {'passed' if decrypted_aes128 == test_data else 'failed'}")

    # 测试 AES-256-CBC。
    aes256 = AES256CBC(key="test_key_123456")
    encrypted_aes256 = aes256.encrypt(test_data)
    decrypted_aes256 = aes256.decrypt(encrypted_aes256)
    print(f"AES-256-CBC test: {'passed' if decrypted_aes256 == test_data else 'failed'}")

    # 测试 SM4-CBC。
    try:
        sm4 = SM4CBC(key="test_key_123456")
        encrypted_sm4 = sm4.encrypt(test_data)
        decrypted_sm4 = sm4.decrypt(encrypted_sm4)
        print(f"SM4-CBC test: {'passed' if decrypted_sm4 == test_data else 'failed'}")
    except Exception as e:
        print(f"SM4-CBC test failed: {e}")
