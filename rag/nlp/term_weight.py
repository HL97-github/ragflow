"""
【这个文件是干什么的？】
计算词项权重，为检索查询和相似度比较提供重要性评分。

=====
【在项目中的角色】
它是检索排序前的特征提取组件，把分词结果转换成可加权的 term 列表。

=====
【几个初学者需要知道的概念】
1. 词频、文档频率和实体类型都会影响词项权重。
2. 停用词过滤能减少噪声。
3. 权重结果既能参与构造查询，也能参与局部相似度计算。

=====
【谁调用它？】
`rag.nlp.query`、`rag.nlp.search` 等检索前处理模块都会依赖它。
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
import math
import json
import re
import os
import numpy as np
from rag.nlp import rag_tokenizer
from common.file_utils import get_project_base_directory


class Dealer:
    """
    做什么：
    - 封装词项预处理与权重计算逻辑。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def __init__(self):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.stop_words = set(
            [
                "请问",
                "您",
                "你",
                "我",
                "他",
                "是",
                "的",
                "就",
                "有",
                "于",
                "及",
                "即",
                "在",
                "为",
                "最",
                "有",
                "从",
                "以",
                "了",
                "将",
                "与",
                "吗",
                "吧",
                "中",
                "#",
                "什么",
                "怎么",
                "哪个",
                "哪些",
                "啥",
                "相关",
            ]
        )

        def load_dict(fnm):
            """
            做什么：
            - 获取 `load_dict` 相关的数据、配置或中间结果。

            关键参数：
            - `fnm`：参数 `fnm`，供当前函数内部逻辑使用。

            返回：
            - 返回获取到的数据或配置结果。
            """
            res = {}
            with open(fnm, "r") as f:
                while True:
                    line = f.readline()
                    if not line:
                        break
                    arr = line.replace("\n", "").split("\t")
                    if len(arr) < 2:
                        res[arr[0]] = 0
                    else:
                        res[arr[0]] = int(arr[1])

            c = 0
            for _, v in res.items():
                c += v
            if c == 0:
                return set(res.keys())
            return res

        fnm = os.path.join(get_project_base_directory(), "rag/res")
        self.ne, self.df = {}, {}
        try:
            with open(os.path.join(fnm, "ner.json"), "r") as f:
                self.ne = json.load(f)
        except Exception:
            logging.warning("Load ner.json FAIL!")
        try:
            self.df = load_dict(os.path.join(fnm, "term.freq"))
        except Exception:
            logging.warning("Load term.freq FAIL!")

    def pretoken(self, txt, num=False, stpwd=True):
        """
        做什么：
        - 对原始文本做预清洗，为后续分词和权重计算做准备。

        关键参数：
        - `txt`：待处理的文本内容。
        - `num`：参数 `num`，供当前函数内部逻辑使用。
        - `stpwd`：参数 `stpwd`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        patt = [r"[~—\t @#%!<>,\.\?\":;'\{\}\[\]_=\(\)\|，。？》•●○↓《；‘’：“”【¥ 】…￥！、·（）×`&\\/「」\\]"]
        rewt = []
        for p, r in rewt:
            txt = re.sub(p, r, txt)

        res = []
        for t in rag_tokenizer.tokenize(txt).split():
            tk = t
            if (stpwd and tk in self.stop_words) or (re.match(r"[0-9]$", tk) and not num):
                continue
            for p in patt:
                if re.match(p, t):
                    tk = "#"
                    break
            # tk = re.sub(r"([\+\\-])", r"\\\1", tk)
            if tk != "#" and tk:
                res.append(tk)
        return res

    def token_merge(self, tks):
        """
        做什么：
        - 合并切分后的短 token，得到更稳定的词项序列。

        关键参数：
        - `tks`：参数 `tks`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        def one_term(t):
            """
            做什么：
            - 执行 `one_term` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `t`：参数 `t`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            return len(t) == 1 or re.match(r"[0-9a-z]{1,2}$", t)

        res, i = [], 0
        while i < len(tks):
            j = i
            if i == 0 and one_term(tks[i]) and len(tks) > 1 and (len(tks[i + 1]) > 1 and not re.match(r"[0-9a-zA-Z]", tks[i + 1])):  # 多 工位
                res.append(" ".join(tks[0:2]))
                i = 2
                continue

            while j < len(tks) and tks[j] and tks[j] not in self.stop_words and one_term(tks[j]):
                j += 1
            if j - i > 1:
                if j - i < 5:
                    res.append(" ".join(tks[i:j]))
                    i = j
                else:
                    res.append(" ".join(tks[i : i + 2]))
                    i = i + 2
            else:
                if len(tks[i]) > 0:
                    res.append(tks[i])
                i += 1
        return [t for t in res if t]

    def ner(self, t):
        """
        做什么：
        - 执行 `ner` 对应的文本处理或检索辅助逻辑。

        关键参数：
        - `t`：参数 `t`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        if not self.ne:
            return ""
        res = self.ne.get(t, "")
        if res:
            return res

    def split(self, txt):
        """
        做什么：
        - 把输入文本按当前规则拆分成更合适的片段。

        关键参数：
        - `txt`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        tks = []
        for t in re.sub(r"[ \t]+", " ", txt).split():
            if tks and re.match(r".*[a-zA-Z]$", tks[-1]) and re.match(r".*[a-zA-Z]$", t) and tks and self.ne.get(t, "") != "func" and self.ne.get(tks[-1], "") != "func":
                tks[-1] = tks[-1] + " " + t
            else:
                tks.append(t)
        return tks

    def weights(self, tks, preprocess=True):
        """
        做什么：
        - 计算输入词项的权重分布。

        关键参数：
        - `tks`：参数 `tks`，供当前函数内部逻辑使用。
        - `preprocess`：参数 `preprocess`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        num_pattern = re.compile(r"[0-9,.]{2,}$")
        short_letter_pattern = re.compile(r"[a-z]{1,2}$")
        num_space_pattern = re.compile(r"[0-9. -]{2,}$")
        letter_pattern = re.compile(r"[a-z. -]+$")

        def ner(t):
            """
            做什么：
            - 执行 `ner` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `t`：参数 `t`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            if num_pattern.match(t):
                return 2
            if short_letter_pattern.match(t):
                return 0.01
            if not self.ne or t not in self.ne:
                return 1
            m = {"toxic": 2, "func": 1, "corp": 3, "loca": 3, "sch": 3, "stock": 3, "firstnm": 1}
            return m[self.ne[t]]

        def postag(t):
            """
            做什么：
            - 执行 `postag` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `t`：参数 `t`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            t = rag_tokenizer.tag(t)
            if t in set(["r", "c", "d"]):
                return 0.3
            if t in set(["ns", "nt"]):
                return 3
            if t in set(["n"]):
                return 2
            if re.match(r"[0-9-]+", t):
                return 2
            return 1

        def freq(t):
            """
            做什么：
            - 执行 `freq` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `t`：参数 `t`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            if num_space_pattern.match(t):
                return 3
            s = rag_tokenizer.freq(t)
            if not s and letter_pattern.match(t):
                return 300
            if not s:
                s = 0

            if not s and len(t) >= 4:
                s = [tt for tt in rag_tokenizer.fine_grained_tokenize(t).split() if len(tt) > 1]
                if len(s) > 1:
                    s = np.min([freq(tt) for tt in s]) / 6.0
                else:
                    s = 0

            return max(s, 10)

        def df(t):
            """
            做什么：
            - 执行 `df` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `t`：参数 `t`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            if num_space_pattern.match(t):
                return 5
            if t in self.df:
                return self.df[t] + 3
            elif letter_pattern.match(t):
                return 300
            elif len(t) >= 4:
                s = [tt for tt in rag_tokenizer.fine_grained_tokenize(t).split() if len(tt) > 1]
                if len(s) > 1:
                    return max(3, np.min([df(tt) for tt in s]) / 6.0)

            return 3

        def idf(s, N):
            """
            做什么：
            - 执行 `idf` 对应的文本处理或检索辅助逻辑。

            关键参数：
            - `s`：参数 `s`，供当前函数内部逻辑使用。
            - `N`：参数 `N`，供当前函数内部逻辑使用。

            返回：
            - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
            """
            return math.log10(10 + ((N - s + 0.5) / (s + 0.5)))

        tw = []
        if not preprocess:
            idf1 = np.array([idf(freq(t), 10000000) for t in tks])
            idf2 = np.array([idf(df(t), 1000000000) for t in tks])
            wts = (0.3 * idf1 + 0.7 * idf2) * np.array([ner(t) * postag(t) for t in tks])
            wts = [s for s in wts]
            tw = list(zip(tks, wts))
        else:
            for tk in tks:
                tt = self.token_merge(self.pretoken(tk, True))
                idf1 = np.array([idf(freq(t), 10000000) for t in tt])
                idf2 = np.array([idf(df(t), 1000000000) for t in tt])
                wts = (0.3 * idf1 + 0.7 * idf2) * np.array([ner(t) * postag(t) for t in tt])
                wts = [s for s in wts]
                tw.extend(zip(tt, wts))

        S = np.sum([s for _, s in tw])
        return [(t, s / S) for t, s in tw]
