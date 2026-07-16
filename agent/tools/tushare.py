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
TuShare 财经快讯工具
================================================================================

【这个文件是干什么的？】
这个文件封装 TuShare 财经新闻接口，用于抓取指定时间段内的新闻并按关键词过滤。
【在项目中的角色】
它属于金融资讯类工具，适合在证券研究或舆情跟踪任务里快速筛选相关新闻。
【几个初学者需要知道的概念】
- TuShare 提供结构化财经数据接口。
- 模块会先拉取新闻列表，再按关键词过滤正文。
- 这个模块沿用较早的 `ComponentBase` 节点接口。
【谁调用它？】
通常由财经分析工作流、市场监测节点，或 Agent 在需要补充财经快讯时调用。
================================================================================
"""

import json
import logging
from abc import ABC
import pandas as pd
import time
import requests
from agent.component.base import ComponentBase, ComponentParamBase
from common.http_client import DEFAULT_TIMEOUT


class TuShareParam(ComponentParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.token = "xxx"
        self.src = "eastmoney"
        self.start_date = "2024-01-01 09:00:00"
        self.end_date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        self.keyword = ""

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.src, "Quick News Source", ["sina", "wallstreetcn", "10jqka", "eastmoney", "yuncaijing", "fenghuang", "jinrongjie"])


class TuShare(ComponentBase, ABC):
    """实现 `TuShare` 相关功能。"""
    component_name = "TuShare"

    def _run(self, history, **kwargs):
        """执行内部运行流程。"""
        if self.check_if_canceled("TuShare processing"):
            return

        ans = self.get_input()
        ans = ",".join(ans["content"]) if "content" in ans else ""
        if not ans:
            return TuShare.be_output("")

        try:
            if self.check_if_canceled("TuShare processing"):
                return

            tus_res = []
            params = {"api_name": "news", "token": self._param.token, "params": {"src": self._param.src, "start_date": self._param.start_date, "end_date": self._param.end_date}}
            response = requests.post(url="http://api.tushare.pro", data=json.dumps(params).encode("utf-8"), timeout=DEFAULT_TIMEOUT)
            response = response.json()
            if self.check_if_canceled("TuShare processing"):
                return
            if response["code"] != 0:
                return TuShare.be_output(response["msg"])
            df = pd.DataFrame(response["data"]["items"])
            df.columns = response["data"]["fields"]
            if self.check_if_canceled("TuShare processing"):
                return
            keyword = self._param.keyword or ans
            logging.info(
                "TuShare news filter keyword source=%s",
                "param.keyword" if self._param.keyword else "upstream_input",
            )
            tus_res.append({"content": (df[df["content"].str.contains(keyword, case=False, na=False, regex=False)]).to_markdown()})
        except Exception as e:
            if self.check_if_canceled("TuShare processing"):
                return
            return TuShare.be_output("**ERROR**: " + str(e))

        if not tus_res:
            return TuShare.be_output("")

        return pd.DataFrame(tus_res)
