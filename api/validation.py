#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
启动前环境自检（Python 版本 + NLTK 语料下载）
================================================================================

【这个文件是干什么的？】
  在真正启动业务逻辑之前，先做两件事：
    1. 检查当前 Python 版本是否够用（要求 >= 3.10）
    2. 尝试下载 NLTK 需要的语料（词形还原、分句等 NLP 小工具会用到）

【在项目中的角色】
  - 通常被主程序或其他入口「import 一次」就触发执行（见文件底部的调用）。
  - 注意：只要 `import api.validation`，就会跑 `python_version_validation()`，
    以及后面那段下载 NLTK 的代码——这是「导入即副作用」的典型写法。

【几个初学者需要知道的概念】
  - sys.version_info：当前解释器版本，形状类似 (3, 12, 0, ...)，可以直接和元组比较。
  - NLTK：自然语言处理工具包；`wordnet` / `punkt_tab` 是它的数据包名。
  - multiprocessing.Pool：开子进程去干活；这里用来避免下载卡住主进程太久，
    并设置 60 秒超时。

【谁调用它？】
  - 服务启动链路会 import 本模块；失败时可能打印 WARNING，但不一定阻止启动
    （NLTK 下载失败只警告；Python 版本不够会 sys.exit(1)）。
================================================================================
"""

import logging
import sys


def python_version_validation():
    """校验 Python 版本：必须 >= 3.10，否则直接退出进程。"""
    # Check python version
    required_python_version = (3, 10)
    if sys.version_info < required_python_version:
        logging.info(
            f"Required Python: >= {required_python_version[0]}.{required_python_version[1]}. Current Python version: {sys.version_info[0]}.{sys.version_info[1]}."
        )
        # 版本不够时退出码 1，表示异常终止（方便脚本/容器判断启动失败）
        sys.exit(1)
    else:
        logging.info(f"Python version: {sys.version_info[0]}.{sys.version_info[1]}")


# 模块一被 import 就立刻执行版本检查
python_version_validation()


# Download nltk data
def download_nltk_data():
    """在子进程里静默下载 NLTK 语料（wordnet、punkt_tab）。"""
    import nltk
    # halt_on_error=False：某包失败不抛死；quiet=True：少打印噪音
    nltk.download('wordnet', halt_on_error=False, quiet=True)
    nltk.download('punkt_tab', halt_on_error=False, quiet=True)


try:
    # 用进程池跑下载，并最多等 60 秒，避免网络差时一直卡住启动
    from multiprocessing import Pool
    pool = Pool(processes=1)
    thread = pool.apply_async(download_nltk_data)
    binary = thread.get(timeout=60)
except Exception:
    # ANSI 颜色转义：红底白字 WARNING，提醒运维/开发者注意
    print('\x1b[6;37;41m WARNING \x1b[0m' + "Downloading NLTK data failure.", flush=True)
