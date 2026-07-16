"""
【这个文件是干什么的？】
提供同义词加载、刷新与查询能力。

=====
【在项目中的角色】
它位于查询扩展层，负责把本地词典、Redis 热更新和 WordNet 回退整合成统一接口。

=====
【几个初学者需要知道的概念】
1. 同义词扩展可以提高召回率。
2. 热更新字典适合在线调整搜索效果。
3. 回退到通用词库时要注意不要引入过多噪声。

=====
【谁调用它？】
`rag.nlp.query.FulltextQueryer` 会直接调用它扩展查询词。
"""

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

import logging
import json
import os
import time
import re
from nltk.corpus import wordnet
from common.file_utils import get_project_base_directory


# 强制 NLTK 先同步加载一次语料，避免并发任务触发延迟加载竞争。
# 这样可以避开懒加载阶段的竞争条件。
try:
    wordnet.ensure_loaded()
except Exception:
    logging.warning("Fail to load wordnet.ensure_loaded()")


class Dealer:
    """
    做什么：
    - 封装同义词字典的加载、刷新与查询能力。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def __init__(self, redis=None):

        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `redis`：参数 `redis`，供当前函数内部逻辑使用。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.lookup_num = 100000000
        self.load_tm = time.time() - 1000000
        self.dictionary = None
        path = os.path.join(get_project_base_directory(), "rag/res", "synonym.json")
        try:
            with open(path, "r") as f:
                self.dictionary = json.load(f)

            self.dictionary = {(k.lower() if isinstance(k, str) else k): v for k, v in self.dictionary.items()}
        except Exception:
            logging.warning("Missing synonym.json")
            self.dictionary = {}

        if not redis:
            logging.warning("Realtime synonym is disabled, since no redis connection.")
        if not len(self.dictionary.keys()):
            logging.warning("Fail to load synonym")

        self.redis = redis
        self.load()

    def load(self):
        """
        做什么：
        - 加载或刷新当前对象依赖的数据。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if not self.redis:
            return

        if self.lookup_num < 100:
            return
        tm = time.time()
        if tm - self.load_tm < 3600:
            return

        self.load_tm = time.time()
        self.lookup_num = 0
        d = self.redis.get("kevin_synonyms")
        if not d:
            return
        try:
            d = json.loads(d)
            self.dictionary = d
        except Exception as e:
            logging.error("Fail to load synonym!" + str(e))

    def lookup(self, tk, topn=8):
        """
        做什么：
        - 查询给定词项对应的扩展结果。

        关键参数：
        - `tk`：参数 `tk`，供当前函数内部逻辑使用。
        - `topn`：返回前 N 个结果。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if not tk or not isinstance(tk, str):
            return []

        # 1）先查自定义词典，此时键和值都已经是小写规范化形式。
        self.lookup_num += 1
        self.load()
        key = re.sub(r"[ \t]+", " ", tk.strip())
        res = self.dictionary.get(key, [])
        if isinstance(res, str):
            res = [res]
        if res:  # Found in dictionary → return directly
            return res[:topn]

        # 2）如果词典没命中且 token 全是字母，则回退到 WordNet。
        if re.fullmatch(r"[a-z]+", tk):
            wn_set = {re.sub("_", " ", syn.name().split(".")[0]) for syn in wordnet.synsets(tk)}
            wn_set.discard(tk)  # Remove the original token itself
            wn_res = [t for t in wn_set if t]
            return wn_res[:topn]

        # 3）如果两边都没有结果，就返回空列表。
        return []


if __name__ == "__main__":
    dl = Dealer()
    print(dl.dictionary)
