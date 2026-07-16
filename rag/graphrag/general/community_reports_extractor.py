# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License


"""
================================================================================
功能概述：负责通用 GraphRAG 流程中的抽取、索引、社区或提示词能力。
================================================================================

【这个文件是干什么的？】
  功能概述：负责通用 GraphRAG 流程中的抽取、索引、社区或提示词能力。
  核心流程：主要流程围绕知识图谱抽取、图后处理、社区报告或对应提示词展开。
  关键对象：关键对象通常包括 `community_reports_extractor` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import asyncio
import logging
import json
import os
import re
from typing import Any, Awaitable, Callable
from dataclasses import dataclass
import networkx as nx
import pandas as pd

from api.db.services.task_service import has_canceled
from common.exceptions import TaskCanceledException
from rag.graphrag.general import leiden
from rag.graphrag.general.community_report_prompt import COMMUNITY_REPORT_PROMPT
from rag.graphrag.general.extractor import Extractor
from rag.graphrag.general.leiden import add_community_info2graph
from rag.graphrag.checkpoints import community_checkpoint_key
from rag.llm.chat_model import Base as CompletionLLM
from rag.graphrag.utils import perform_variable_replacements, dict_has_keys_with_types, chat_limiter
from common.token_utils import num_tokens_from_string


@dataclass
class CommunityReportsResult:
    """封装 社区、报告、result 相关能力，作为当前模块的核心对象之一。"""

    output: list[str]
    structured_output: list[dict]


class CommunityReportsExtractor(Extractor):
    """封装 社区、报告、extractor 相关能力，作为当前模块的核心对象之一。"""

    _extraction_prompt: str
    _output_formatter_prompt: str
    _max_report_length: int

    def __init__(
        self,
        llm_invoker: CompletionLLM,
        max_report_length: int | None = None,
    ):
        """初始化 `CommunityReportsExtractor` 实例，保存后续执行所需的配置、依赖与运行状态。"""
        super().__init__(llm_invoker)
        """Init method definition."""
        self._llm = llm_invoker
        self._extraction_prompt = COMMUNITY_REPORT_PROMPT
        self._max_report_length = max_report_length or 1500

    async def __call__(
        self,
        graph: nx.Graph,
        callback: Callable | None = None,
        task_id: str = "",
        checkpoints: dict[str, Any] | None = None,
        save_checkpoint: Callable[[str, Any], Awaitable[bool]] | None = None,
    ):
        """执行 `CommunityReportsExtractor` 的主入口逻辑，并返回本轮处理结果。"""
        enable_timeout_assertion = os.environ.get("ENABLE_TIMEOUT_ASSERTION")
        for node_degree in graph.degree:
            graph.nodes[str(node_degree[0])]["rank"] = int(node_degree[1])

        communities: dict[str, dict[str, list]] = leiden.run(graph, {})
        total = sum([len(comm.items()) for _, comm in communities.items()])
        res_str = []
        res_dict = []
        over, token_count = 0, 0
        checkpoints = checkpoints or {}

        async def extract_community_report(level, community):
            """抽取社区、报告相关内容，服务当前模块的内部流程。"""
            nonlocal res_str, res_dict, over, token_count
            if task_id:
                if has_canceled(task_id):
                    logging.info(f"Task {task_id} cancelled during community report extraction.")
                    raise TaskCanceledException(f"Task {task_id} was cancelled")

            cm_id, cm = community
            weight = cm["weight"]
            ents = cm["nodes"]
            if len(ents) < 2:
                return
            checkpoint_key = community_checkpoint_key(str(level), str(cm_id), list(ents))
            checkpoint = checkpoints.get(checkpoint_key)
            if isinstance(checkpoint, dict):
                response = checkpoint.get("structured_output")
                output = checkpoint.get("output")
                if isinstance(response, dict) and isinstance(output, str):
                    add_community_info2graph(graph, response.get("entities", ents), response.get("title", ""))
                    res_str.append(output)
                    res_dict.append(response)
                    over += 1
                    if callback:
                        callback(msg=f"Communities: {over}/{total}, used tokens: {token_count}")
                    return
            ent_list = [{"entity": ent, "description": graph.nodes[ent]["description"]} for ent in ents]
            ent_df = pd.DataFrame(ent_list)

            rela_list = []
            k = 0
            for i in range(0, len(ents)):
                if k >= 10000:
                    break
                for j in range(i + 1, len(ents)):
                    if k >= 10000:
                        break
                    edge = graph.get_edge_data(ents[i], ents[j])
                    if edge is None:
                        continue
                    rela_list.append({"source": ents[i], "target": ents[j], "description": edge["description"]})
                    k += 1
            rela_df = pd.DataFrame(rela_list)

            prompt_variables = {"entity_df": ent_df.to_csv(index_label="id"), "relation_df": rela_df.to_csv(index_label="id")}
            text = perform_variable_replacements(self._extraction_prompt, variables=prompt_variables)
            async with chat_limiter:
                try:
                    timeout = 180 if enable_timeout_assertion else 1000000000
                    response = await asyncio.wait_for(self._async_chat(text, [{"role": "user", "content": "Output:"}], {}, task_id), timeout=timeout)
                except asyncio.TimeoutError:
                    logging.warning("extract_community_report._async_chat timeout, skipping...")
                    return
                except Exception as e:
                    logging.error(f"extract_community_report._async_chat failed: {e}")
                    return
            token_count += num_tokens_from_string(text + response)
            response = re.sub(r"^[^\{]*", "", response)
            response = re.sub(r"[^\}]*$", "", response)
            response = re.sub(r"\{\{", "{", response)
            response = re.sub(r"\}\}", "}", response)
            logging.debug(response)
            try:
                response = json.loads(response)
            except json.JSONDecodeError as e:
                logging.error(f"Failed to parse JSON response: {e}")
                logging.error(f"Response content: {response}")
                return
            if not dict_has_keys_with_types(
                response,
                [
                    ("title", str),
                    ("summary", str),
                    ("findings", list),
                    ("rating", float),
                    ("rating_explanation", str),
                ],
            ):
                return
            response["weight"] = weight
            response["entities"] = ents
            add_community_info2graph(graph, ents, response["title"])
            output = self._get_text_output(response)
            if save_checkpoint:
                await save_checkpoint(checkpoint_key, {"structured_output": response, "output": output})
            res_str.append(output)
            res_dict.append(response)
            over += 1
            if callback:
                callback(msg=f"Communities: {over}/{total}, used tokens: {token_count}")

        st = asyncio.get_running_loop().time()
        tasks = []
        for level, comm in communities.items():
            logging.info(f"Level {level}: Community: {len(comm.keys())}")
            for community in comm.items():
                if task_id and has_canceled(task_id):
                    logging.info(f"Task {task_id} cancelled before community processing.")
                    raise TaskCanceledException(f"Task {task_id} was cancelled")
                tasks.append(asyncio.create_task(extract_community_report(level, community)))
        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as e:
            logging.error(f"Error in community processing: {e}")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if callback:
            callback(msg=f"Community reports done in {asyncio.get_running_loop().time() - st:.2f}s, used tokens: {token_count}")

        return CommunityReportsResult(
            structured_output=res_dict,
            output=res_str,
        )

    def _get_text_output(self, parsed_output: dict) -> str:
        """获取文本、output相关信息，供当前流程继续使用。"""
        title = parsed_output.get("title", "Report")
        summary = parsed_output.get("summary", "")
        findings = parsed_output.get("findings", [])

        def finding_summary(finding: dict):
            """处理 `finding_summary` 的内部逻辑，围绕 finding、摘要 完成当前步骤需要的转换或编排。"""
            if isinstance(finding, str):
                return finding
            return finding.get("summary")

        def finding_explanation(finding: dict):
            """处理 `finding_explanation` 的内部逻辑，围绕 finding、explanation 完成当前步骤需要的转换或编排。"""
            if isinstance(finding, str):
                return ""
            return finding.get("explanation")

        report_sections = "\n\n".join(f"## {finding_summary(f)}\n\n{finding_explanation(f)}" for f in findings)
        return f"# {title}\n\n{summary}\n\n{report_sections}"
