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
学校实体辅助模块
================================================================================

【这个文件是干什么的？】
  加载学校基础表、优质学校集合与排名信息，并提供学校名称切分、匹配和优质判断能力。

【在项目中的角色】
  - 位于简历实体词表层，负责教育背景相关的学校识别与排名补充。
  - 模块导入时会初始化学校数据表和优质学校集合，供多个查询函数复用。

【几个初学者需要知道的概念】
  - 学校资源文件会在导入时立即加载，因此这个模块带有明显的初始化副作用。
  - 学校名称匹配不仅要看中文名，也会兼顾英文名与清洗后的归一化形式。

【谁调用它？】
  - `step_two.py` 会调用本模块参与学校标准化和学校等级特征生成。
  - 需要教育背景分析的其他逻辑也可能直接使用这里的匹配函数。
================================================================================
"""

import os
import json
import re
import copy
import pandas as pd

current_file_path = os.path.dirname(os.path.abspath(__file__))
TBL = pd.read_csv(os.path.join(current_file_path, "res/schools.csv"), sep="\t", header=0).fillna("")
TBL["name_en"] = TBL["name_en"].map(lambda x: x.lower().strip())
with open(os.path.join(current_file_path, "res/good_sch.json"), "r", encoding="utf-8") as f:
    GOOD_SCH = json.load(f)
GOOD_SCH = set([re.sub(r"[,. &（）()]+", "", c) for c in GOOD_SCH])


def loadRank(fnm):
    """把学校排名信息加载到学校数据表中。"""
    global TBL
    TBL["rank"] = 1000000
    with open(fnm, "r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip("\n").split(",")
            try:
                nm, rk = line[0].strip(), int(line[1])
                # assert len(TBL[((TBL.name_cn == nm) | (TBL.name_en == nm))]),f"<{nm}>"
                TBL.loc[((TBL.name_cn == nm) | (TBL.name_en == nm)), "rank"] = rk
            except Exception:
                pass


loadRank(os.path.join(current_file_path, "res/school.rank.csv"))


def split(txt):
    """按学校名称规则切分输入文本。"""
    tks = []
    for t in re.sub(r"[ \t]+", " ", txt).split():
        if tks and re.match(r".*[a-zA-Z]$", tks[-1]) and re.match(r"[a-zA-Z]", t) and tks:
            tks[-1] = tks[-1] + " " + t
        else:
            tks.append(t)
    return tks


def select(nm):
    """根据学校名称或别名查询学校记录。"""
    global TBL
    if not nm:
        return
    if isinstance(nm, list):
        nm = str(nm[0])
    nm = split(nm)[0]
    nm = str(nm).lower().strip()
    nm = re.sub(r"[(（][^()（）]+[)）]", "", nm.lower())
    nm = re.sub(r"(^the |[,.&（）();；·]+|^(英国|美国|瑞士))", "", nm)
    nm = re.sub(r"大学.*学院", "大学", nm)
    tbl = copy.deepcopy(TBL)
    tbl["hit_alias"] = tbl["alias"].map(lambda x: nm in set(x.split("+")))
    res = tbl[((tbl.name_cn == nm) | (tbl.name_en == nm) | tbl.hit_alias)]
    if res.empty:
        return

    return json.loads(res.to_json(orient="records"))[0]


def is_good(nm):
    """判断学校名称是否属于优质学校集合。"""
    global GOOD_SCH
    nm = re.sub(r"[(（][^()（）]+[)）]", "", nm.lower())
    nm = re.sub(r"[''`‘’“”,. &（）();；]+", "", nm)
    return nm in GOOD_SCH
