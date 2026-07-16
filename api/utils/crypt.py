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
RSA 加解密密码工具（配合 conf/public.pem 与 conf/private.pem）
================================================================================

【这个文件是干什么的？】
  用项目配置目录里的 RSA 公钥加密、私钥解密密码相关字符串。
  约定：`decrypt(crypt(input))` 得到的并不是原文，而是原文的 Base64 形式——
  与前端 / ragflow_cli 使用同一套规则。

【在项目中的角色】
  - CLI、登录等需要处理「传输中加密密码」的场景。
  - 密钥文件在 `conf/public.pem`、`conf/private.pem`，口令字符串固定为 "Welcome"。

【几个初学者需要知道的概念】
  - RSA：非对称加密；公钥加密、私钥解密。
  - PKCS1_v1_5：常见的 RSA 填充方案之一（注意：现代更推荐 OAEP，这里是历史协议）。
  - decrypt2：兼容另一种客户端实现（长度 127 时补 0x00 前缀等特殊处理）。

【谁调用它？】
  - 命令行 `python -m ... crypt`（本文件 `__main__`）、以及服务端解密前端传来密文的路径。
================================================================================
"""

import base64
import os
import sys
from pathlib import Path
from Cryptodome.PublicKey import RSA
from Cryptodome.Cipher import PKCS1_v1_5 as Cipher_pkcs1_v1_5
from common.file_utils import get_project_base_directory


def crypt(line):
    """
    用公钥加密：明文先 Base64，再 RSA，再整体 Base64。

    decrypt(crypt(input_string)) == base64(input_string)，which frontend and ragflow_cli use.
    """
    file_path = os.path.join(get_project_base_directory(), "conf", "public.pem")
    rsa_key = RSA.importKey(Path(file_path).read_text(), "Welcome")
    cipher = Cipher_pkcs1_v1_5.new(rsa_key)
    # 先对明文做一层 Base64，再对「这个 Base64 字符串的字节」做 RSA
    password_base64 = base64.b64encode(line.encode('utf-8')).decode("utf-8")
    encrypted_password = cipher.encrypt(password_base64.encode())
    return base64.b64encode(encrypted_password).decode('utf-8')


def decrypt(line):
    """用私钥解密 crypt() 的产物，得到中间层 Base64 字符串（utf-8）。"""
    file_path = os.path.join(get_project_base_directory(), "conf", "private.pem")
    rsa_key = RSA.importKey(Path(file_path).read_text(), "Welcome")
    cipher = Cipher_pkcs1_v1_5.new(rsa_key)
    # 第二个参数是解密失败时的 sentinel（占位返回值/报错信息）
    return cipher.decrypt(base64.b64decode(line), "Fail to decrypt password!").decode('utf-8')


def decrypt2(crypt_text):
    """
    兼容另一种密文格式的解密：若解码后长度为 127，补一个前导 0x00 到 128 字节。
    最终再 Base64 解码得到真正明文。
    """
    from base64 import b64decode, b16decode
    from Crypto.Cipher import PKCS1_v1_5 as Cipher_PKCS1_v1_5
    from Crypto.PublicKey import RSA
    decode_data = b64decode(crypt_text)
    if len(decode_data) == 127:
        # 有些客户端漏了最高位 0，导致 127 字节；补回成标准 128 字节块
        hex_fixed = '00' + decode_data.hex()
        decode_data = b16decode(hex_fixed.upper())

    file_path = os.path.join(get_project_base_directory(), "conf", "private.pem")
    pem = Path(file_path).read_text()
    rsa_key = RSA.importKey(pem, "Welcome")
    cipher = Cipher_PKCS1_v1_5.new(rsa_key)
    decrypt_text = cipher.decrypt(decode_data, None)
    return (b64decode(decrypt_text)).decode()


if __name__ == "__main__":
    # 用法示例：python api/utils/crypt.py 'your-password'
    passwd = crypt(sys.argv[1])
    print(passwd)
    print(decrypt(passwd))
