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
AkShare A 股新闻工具
================================================================================

【这个文件是干什么的？】
这个文件封装了一个基于 AkShare 的股票新闻工具，用来按股票代码抓取东方财富上的相关新闻。
【在项目中的角色】
它属于金融信息类外部工具，供 Agent 在回答 A 股公司动态、新闻摘要和市场跟踪类问题时调用。
【几个初学者需要知道的概念】
- AkShare 是常见的 Python 金融数据接口库。
- 这里的 `Param` 类负责声明工具参数，`Tool` 类负责真正执行查询。
- `formalized_content` 是下游节点更容易消费的稳定文本输出。
【谁调用它？】
通常由带工具调用能力的 Agent、工作流里的工具节点，或 LLM 自动选择后通过 `ToolBase.invoke()` 调用。
================================================================================
"""

import logging
import os
import time
from abc import ABC
from agent.tools.base import ToolMeta, ToolParamBase, ToolBase
from common.connection_utils import timeout


class AkShareParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "akshare_stock_news",
            "description": "AkShare retrieves the latest news articles for a given Chinese A-share stock from East Money (东方财富).",
            "parameters": {
                "query": {
                    "type": "string",
                    "description": "The stock symbol/code to fetch news for, e.g. '600519'.",
                    "default": "{sys.query}",
                    "required": True,
                }
            },
        }
        super().__init__()
        self.top_n = 10

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_positive_integer(self.top_n, "Top N")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"query": {"name": "Stock symbol", "type": "line"}}


class AkShare(ToolBase, ABC):
    """实现 `AkShare` 相关功能。"""
    component_name = "AkShare"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 12)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("AkShare processing"):
            return

        symbol = kwargs.get("query")
        if not symbol:
            self.set_output("formalized_content", "")
            return ""

        last_e = None
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("AkShare processing"):
                return

            try:
                import akshare as ak

                df = ak.stock_news_em(symbol=symbol).head(self._param.top_n)

                if self.check_if_canceled("AkShare processing"):
                    return

                items = ['<a href="{}">{}</a>\n 新闻内容: {} \n发布时间:{} \n文章来源: {}'.format(i["新闻链接"], i["新闻标题"], i["新闻内容"], i["发布时间"], i["文章来源"]) for _, i in df.iterrows()]
                res = "\n\n".join(items)
                self.set_output("formalized_content", res)
                return res
            except Exception as e:
                if self.check_if_canceled("AkShare processing"):
                    return

                last_e = e
                logging.exception(f"AkShare error: {e}")
                time.sleep(self._param.delay_after_error)

        if last_e:
            self.set_output("_ERROR", str(last_e))
            return f"AkShare error: {last_e}"

        assert False, self.output()

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Looking up the latest stock news for: {}".format(self.get_input().get("query", "-_-!"))
