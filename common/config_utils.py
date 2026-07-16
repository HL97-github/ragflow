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
配置读取与写回工具（你可以把它理解成“service_conf.yaml 的装载器”）
================================================================================

【这个文件是干什么的？】
  负责读取 YAML 配置、合并全局配置和本地覆盖配置，并提供少量配置解密与更新能力。

【在项目中的角色】
  - 是 `common/settings.py` 等模块初始化全局配置时的重要依赖。
  - 把配置文件路径解析、YAML 读写、敏感字段脱敏打印集中在一处。

【几个初学者需要知道的概念】
  - `service_conf.yaml` 是主配置，`local.service_conf.yaml` 会覆盖同名字段。
  - `ruamel.yaml` 是 YAML 解析库，比手写字符串处理更稳妥。
  - 模块级 `CONFIGS` 在 import 时就会加载，所以这个文件会较早参与启动流程。

【谁调用它？】
  - `common/settings.py`、数据库初始化、认证配置、存储配置等启动逻辑。
================================================================================
"""

import copy
import importlib
import logging
import os

from filelock import FileLock
from ruamel.yaml import YAML

from common.constants import SERVICE_CONF
from common.file_utils import get_project_base_directory


def load_yaml_conf(conf_path):
    """读取 YAML 配置文件；相对路径会自动按项目根目录解析。"""
    if not os.path.isabs(conf_path):
        conf_path = os.path.join(get_project_base_directory(), conf_path)
    try:
        with open(conf_path) as f:
            yaml = YAML(typ="safe", pure=True)
            return yaml.load(f)
    except Exception as e:
        raise EnvironmentError("loading yaml file config from {} failed:".format(conf_path), e)


def rewrite_yaml_conf(conf_path, config):
    """把配置对象重新写回 YAML 文件。"""
    if not os.path.isabs(conf_path):
        conf_path = os.path.join(get_project_base_directory(), conf_path)
    try:
        with open(conf_path, "w") as f:
            yaml = YAML(typ="safe")
            yaml.dump(config, f)
    except Exception as e:
        raise EnvironmentError("rewrite yaml file config {} failed:".format(conf_path), e)


def conf_realpath(conf_name):
    """返回配置文件在 `conf/` 目录下的绝对路径。"""
    conf_path = f"conf/{conf_name}"
    return os.path.join(get_project_base_directory(), conf_path)


def read_config(conf_name=SERVICE_CONF):
    """
    读取配置并把本地覆盖层合并到全局配置上。

    规则是：若存在 `local.<conf_name>`，则它的同名键覆盖主配置。
    """
    local_config = {}
    local_path = conf_realpath(f"local.{conf_name}")

    # 先读取本地覆盖配置。
    if os.path.exists(local_path):
        local_config = load_yaml_conf(local_path)
        if not isinstance(local_config, dict):
            raise ValueError(f'Invalid config file: "{local_path}".')

    global_config_path = conf_realpath(conf_name)
    global_config = load_yaml_conf(global_config_path)

    if not isinstance(global_config, dict):
        raise ValueError(f'Invalid config file: "{global_config_path}".')

    global_config.update(local_config)
    return global_config


CONFIGS = read_config()


def show_configs():
    """
    打印当前配置，但会对常见敏感字段做脱敏处理。

    这样既方便排查问题，又避免把密码、access key 直接打到日志里。
    """
    msg = f"Current configs, from {conf_realpath(SERVICE_CONF)}:"
    for k, v in CONFIGS.items():
        if isinstance(v, dict):
            if "password" in v:
                v = copy.deepcopy(v)
                v["password"] = "*" * 8
            if "access_key" in v:
                v = copy.deepcopy(v)
                v["access_key"] = "*" * 8
            if "secret_key" in v:
                v = copy.deepcopy(v)
                v["secret_key"] = "*" * 8
            if "secret" in v:
                v = copy.deepcopy(v)
                v["secret"] = "*" * 8
            if "sas_token" in v:
                v = copy.deepcopy(v)
                v["sas_token"] = "*" * 8
            if "oauth" in k:
                v = copy.deepcopy(v)
                for key, val in v.items():
                    if "client_secret" in val:
                        val["client_secret"] = "*" * 8
            if "authentication" in k:
                v = copy.deepcopy(v)
                for key, val in v.items():
                    if isinstance(val, dict) and "http_secret_key" in val:
                        val["http_secret_key"] = "*" * 8
        msg += f"\n\t{k}: {v}"
    logging.info(msg)


def get_base_config(key, default=None):
    """按键读取基础配置；若缺失，则回退到默认值或同名环境变量。"""
    if key is None:
        return None
    if default is None:
        default = os.environ.get(key.upper())
    return CONFIGS.get(key, default)


def decrypt_database_password(password):
    """
    按配置决定是否解密数据库密码。

    解密函数通过 `encrypt_module` 动态导入，格式约定为 `module_path#function_name`。
    """
    encrypt_password = get_base_config("encrypt_password", False)
    encrypt_module = get_base_config("encrypt_module", False)
    private_key = get_base_config("private_key", None)

    if not password or not encrypt_password:
        return password

    if not private_key:
        raise ValueError("No private key")

    module_fun = encrypt_module.split("#")
    pwdecrypt_fun = getattr(importlib.import_module(module_fun[0]), module_fun[1])

    return pwdecrypt_fun(private_key, password)


def decrypt_database_config(database=None, passwd_key="password", name="database"):
    """读取数据库配置，并只对指定密码字段做解密。"""
    if not database:
        database = get_base_config(name, {})

    database[passwd_key] = decrypt_database_password(database[passwd_key])
    return database


def update_config(key, value, conf_name=SERVICE_CONF):
    """
    线程 / 进程安全地更新配置文件中的单个键。

    这里用 `FileLock`，避免多个进程同时写配置导致文件损坏。
    """
    conf_path = conf_realpath(conf_name=conf_name)
    if not os.path.isabs(conf_path):
        conf_path = os.path.join(get_project_base_directory(), conf_path)

    with FileLock(os.path.join(os.path.dirname(conf_path), ".lock")):
        config = load_yaml_conf(conf_path=conf_path) or {}
        config[key] = value
        rewrite_yaml_conf(conf_path=conf_path, config=config)
