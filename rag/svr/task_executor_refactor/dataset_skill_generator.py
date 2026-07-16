#
# 说明：版权所有 2026 The InfiniFlow Authors。保留所有权利。
#
# 说明：本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件。
# 均按“原样”分发，不附带任何明示或暗示担保，。
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明重构版任务执行器中与 `dataset_skill_generator` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`SkillNode`、`skill_safe_name`、`label_skill_node_one`、`doc_summary_for_skill`、`build_skill_md`、`skill_node_es_row`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Dict, Optional

import numpy as np
import xxhash

from common import settings
from common.constants import LLMType
from common.misc_utils import thread_pool_exec
from common.token_utils import num_tokens_from_string
from rag.nlp import search
from rag.svr.task_executor_refactor.task_context import TaskContext


# 说明：说明：----- tunables ------------------------------------------------------。
# 说明：说明：Stop folding clusters once we've boiled the KB down to ≤ this many。
# 说明：说明：top-level nodes. Mirrors Corpus2Skill's 默认 top-of-tree fan-out.。
SKILL_MAX_TOP_CLUSTERS = 8
# Per-doc 摘要 is built from a budget of this fraction of the chat。
# 说明：说明：模型's 上下文 窗口. Stops adding 分块 once cumulative tokens。
# 说明：说明：hit the cap.。
SKILL_DOC_BUDGET_FRACTION = 0.5
# 说明：说明：Concurrency caps for the two LLM-bound stages.。
SKILL_DOC_SUMMARY_CONCURRENCY = 8
SKILL_LABEL_CONCURRENCY = 10
# 说明：说明：Defensive cap on the clustering loop — a degenerate clustering that。
# 说明：说明：keeps returning N clusters for N inputs would otherwise loop forever.。
SKILL_MAX_TREE_ITERATIONS = 12
# 说明：说明：Page size for the streaming 分块 reader used during 按文档。
# 说明：说明：summarization.。
SKILL_CHUNK_BATCH = 64


# A ``load_分块_for_doc`` callable takes ``(tenant_id, kb_id, doc_id,。
# 批次_size)`` and returns an a同步 iterator of 分块-批次 lists.。
ChunkLoader = Callable[
    [str, str, str],  # 说明：说明：positional: tenant_id, kb_id, doc_id。
    AsyncIterator[list[dict]],
]


@dataclass
class SkillNode:
    """
    概述：
        封装类 `SkillNode` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    level: int
    label: str
    summary: str
    vec: np.ndarray
    doc_ids: list[str]
    doc_texts: dict[str, str] = field(default_factory=dict)
    children: list["SkillNode"] = field(default_factory=list)
    folder_name: str = ""


# 说明：说明：----- helpers -------------------------------------------------------。


def skill_safe_name(text: str, max_len: int = 50) -> str:
    """
    概述：
        执行`skill_safe_name`相关逻辑。
    
    参数：
    - `text`：参数 `text`，含义以当前调用链约定为准。
    - `max_len`：参数 `max_len`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    name = (text or "").lower().strip()
    name = re.sub(r"[^a-z0-9\s-]", "", name)
    name = re.sub(r"\s+", "-", name)
    name = name.strip("-")[:max_len]
    return name


async def label_skill_node_one(
    summary: str,
    chat_mdl,
    semaphore: asyncio.Semaphore,
) -> str:
    """
    概述：
        异步执行`label_skill_node_one`相关逻辑。
    
    参数：
    - `summary`：参数 `summary`，含义以当前调用链约定为准。
    - `chat_mdl`：对话模型实例。
    - `semaphore`：参数 `semaphore`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    async with semaphore:
        try:
            cnt = await chat_mdl.async_chat(
                "You generate short filesystem-safe cluster labels. Reply with the label only.",
                [
                    {
                        "role": "user",
                        "content": (
                            "Generate a short (2-5 word) filesystem-safe label for this cluster. "
                            "Use lowercase(MUST be in the same language as 'Summary'), hyphens instead of spaces. No quotes.\n\n"
                            f"Summary: {(summary or '')[:500]}"
                        ),
                    }
                ],
                {"max_tokens": 20, "temperature": 0.0},
            )
            raw = (cnt or "").strip().lower()
            label = re.sub(r"[^a-z0-9-]", "-", raw)
            label = re.sub(r"-+", "-", label).strip("-")[:50]
            return label or "cluster"
        except Exception:
            logging.exception("skill: label generation failed; using fallback")
            return "cluster"


async def doc_summary_for_skill(
    doc_id: str,
    raptor,
    chat_mdl,
    ctx: TaskContext,
    load_chunks_for_doc: Callable[..., AsyncIterator[list[dict]]],
) -> Optional["SkillNode"]:
    """
    概述：
        异步执行`doc_summary_for_skill`相关逻辑。
    
    参数：
    - `doc_id`：文档 ID。
    - `raptor`：参数 `raptor`，含义以当前调用链约定为准。
    - `chat_mdl`：对话模型实例。
    - `ctx`：执行上下文对象。
    - `load_chunks_for_doc`：参数 `load_chunks_for_doc`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    max_ctx = int(getattr(chat_mdl, "max_length", 4096) or 4096)
    budget = max(512, int(max_ctx * SKILL_DOC_BUDGET_FRACTION))

    accumulated: list[str] = []
    running = 0
    async for batch in load_chunks_for_doc(
        ctx.tenant_id,
        ctx.kb_id,
        doc_id,
        batch_size=SKILL_CHUNK_BATCH,
    ):
        for chunk in batch:
            text = chunk.get("content_with_weight") or ""
            if not isinstance(text, str) or not text:
                continue
            t_tokens = num_tokens_from_string(text)
            if running + t_tokens > budget and accumulated:
                break
            accumulated.append(text)
            running += t_tokens
        else:
            continue
        break

    if not accumulated:
        return None

    result = await raptor._summarize_texts(accumulated, callback=None, task_id="")
    if result is None:
        return None
    title, summary_text, vec = result

    doc_preview = accumulated[0][:600] if accumulated else ""
    return SkillNode(
        level=0,
        label="",  # 说明：说明：filled in phase 5。
        summary=summary_text or title,
        vec=np.asarray(vec),
        doc_ids=[doc_id],
        doc_texts={doc_id: doc_preview},
        children=[],
        folder_name="",  # 说明：说明：filled in phase 5。
    )


def build_skill_md(node: "SkillNode") -> str:
    """
    概述：
        构建`build_skill_md`相关逻辑。
    
    参数：
    - `node`：参数 `node`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    depth = node.level
    name = node.folder_name or node.label or f"cluster-{depth}"
    desc = (node.summary or "")[:300].replace("\n", " ").strip()
    lines: list[str] = [
        "---",
        f"name: {name}",
        "description: >",
        f"  {desc}",
        f"level: {depth}",
        f"num_documents: {len(node.doc_ids)}",
        "---",
        "",
        "## Overview",
        "",
        (node.summary or "").strip() or "(no summary)",
        "",
        "## Contents",
        "",
    ]
    if node.children:
        lines.append("### Sub-groups (directories)")
        lines.append("")
        for child in node.children:
            child_name = child.folder_name or child.label or "cluster"
            summary_snip = (child.summary or "")[:200].replace("\n", " ").strip()
            lines.append(f"- **{child_name}/** ({len(child.doc_ids)} docs): {summary_snip}")
        lines.append("")
    else:
        lines.append(f"### Documents ({len(node.doc_ids)} items)")
        lines.append("")
        for doc_id in node.doc_ids:
            preview = node.doc_texts.get(doc_id, "")
            first_line = (preview.split("\n", 1)[0] if preview else "").strip()[:120]
            lines.append(f"- `{doc_id}`: {first_line}")
        lines.append("")
    return "\n".join(lines)


def skill_node_es_row(ctx: TaskContext, node: "SkillNode") -> Dict:
    """
    概述：
        执行`skill_node_es_row`相关逻辑。
    
    参数：
    - `ctx`：执行上下文对象。
    - `node`：参数 `node`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    kb_id_str = str(ctx.kb_id)
    row_id = xxhash.xxh64(
        f"skill:{kb_id_str}:{node.folder_name}".encode("utf-8", "surrogatepass"),
    ).hexdigest()
    return {
        "id": row_id,
        "kb_id": kb_id_str,
        "doc_id": kb_id_str,  # 说明：说明：KB-scoped sentinel。
        "compile_kwd": "skill",
        "skill_kwd": node.folder_name,
        "depth_int": int(node.level),
        "children_kwd": [c.folder_name for c in node.children],
        "source_doc_ids": list(node.doc_ids),
        "md_with_weight": build_skill_md(node),
        "available_int": 1,
    }


def skill_tree_md_snippet(node: "SkillNode") -> str:
    """
    概述：
        执行`skill_tree_md_snippet`相关逻辑。
    
    参数：
    - `node`：参数 `node`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    md = build_skill_md(node)
    return md.split("\n## Overview", 1)[0].strip()


def skill_tree_node(node: "SkillNode") -> Dict:
    """
    概述：
        执行`skill_tree_node`相关逻辑。
    
    参数：
    - `node`：参数 `node`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    return {
        "skill_kwd": node.folder_name,
        "md_with_weight": skill_tree_md_snippet(node),
        "children_kwd": [skill_tree_node(child) for child in node.children],
    }


def skill_all_es_row(ctx: TaskContext, roots: list["SkillNode"]) -> Dict:
    """
    概述：
        执行`skill_all_es_row`相关逻辑。
    
    参数：
    - `ctx`：执行上下文对象。
    - `roots`：参数 `roots`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    kb_id_str = str(ctx.kb_id)
    row_id = xxhash.xxh64(
        f"skill_all:{kb_id_str}".encode("utf-8", "surrogatepass"),
    ).hexdigest()
    return {
        "id": row_id,
        "kb_id": kb_id_str,
        "doc_id": kb_id_str,
        "compile_kwd": "skill_all",
        "skill_with_weight": json.dumps(
            [skill_tree_node(root) for root in roots],
            ensure_ascii=False,
            indent=2,
        ),
        "available_int": 1,
    }


# 说明：说明：----- 主 entry ----------------------------------------------------。


async def run_corpus2skill(
    ctx: TaskContext,
    embedding_model,
    load_chunks_for_doc: Callable[..., AsyncIterator[list[dict]]],
) -> None:
    """
    概述：
        执行`run_corpus2skill`相关逻辑。
    
    参数：
    - `ctx`：执行上下文对象。
    - `embedding_model`：参数 `embedding_model`，含义以当前调用链约定为准。
    - `load_chunks_for_doc`：参数 `load_chunks_for_doc`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    # 说明：说明：Local imports so the module doesn't drag in the API 服务 layer。
    # 说明：这里补充实现背景、兼容性约束或调用约定。
    # 说明：这里补充实现背景、兼容性约束或调用约定。
    from api.db.services.document_service import DocumentService
    from api.db.services.llm_service import LLMBundle
    from api.db.joint_services.tenant_model_service import (
        get_tenant_default_model_by_type,
    )
    from rag.advanced_rag.knowlege_compile.raptor import (
        RecursiveAbstractiveProcessing4TreeOrganizedRetrieval as Raptor,
    )

    progress = ctx.progress_cb
    progress(0.0, "skill: loading documents")

    # 说明：说明：---- Phase 0: chat 模型 + RAPTOR instance for summarization/clustering.。
    chat_model_config = get_tenant_default_model_by_type(ctx.tenant_id, LLMType.CHAT)
    chat_mdl = LLMBundle(ctx.tenant_id, chat_model_config, lang=ctx.language)

    raptor = Raptor(
        max_cluster=128,
        llm_model=chat_mdl,
        embd_model=embedding_model,
        prompt="Please write a concise summary of the following texts:\n{cluster_content}",
        max_token=256,
        threshold=0.1,
        max_errors=3,
    )

    # 说明：说明：---- Phase 1: 按文档 摘要.。
    all_docs, _ = await thread_pool_exec(
        DocumentService.get_by_kb_id,
        kb_id=ctx.kb_id,
        page_number=0,
        items_per_page=0,
        orderby="create_time",
        desc=False,
        keywords="",
        run_status=[],
        types=[],
        suffix=[],
    )
    eligible_docs = [d for d in (all_docs or []) if d.get("id")]
    if not eligible_docs:
        progress(1.0, "skill: no documents in KB")
        return

    # 说明：说明：Phase-1 gate: bail before spinning up N 按文档 summarizations.。
    if ctx.has_canceled_func(ctx.id):
        progress(-1, "skill: task has been canceled")
        return

    n_docs = len(eligible_docs)
    progress(0.05, f"skill: summarizing {n_docs} document(s)")
    doc_sem = asyncio.Semaphore(SKILL_DOC_SUMMARY_CONCURRENCY)

    async def _summarize_doc(d: Dict) -> Optional[SkillNode]:
        """
        概述：
            异步执行`_summarize_doc`相关逻辑。
        
        参数：
        - `d`：参数 `d`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        async with doc_sem:
            try:
                return await doc_summary_for_skill(
                    d["id"],
                    raptor,
                    chat_mdl,
                    ctx,
                    load_chunks_for_doc,
                )
            except Exception:
                logging.exception(
                    "skill: doc summary failed for doc=%s",
                    d.get("id"),
                )
                return None

    leaf_results = await asyncio.gather(
        *(_summarize_doc(d) for d in eligible_docs),
        return_exceptions=False,
    )
    leaves: list[SkillNode] = [n for n in leaf_results if n is not None]
    if not leaves:
        progress(1.0, "skill: no doc summaries produced")
        return

    # 说明：说明：Post-Phase-1 gate: bail before starting the iterative clustering.。
    if ctx.has_canceled_func(ctx.id):
        progress(-1, "skill: task has been canceled")
        return

    # 说明：说明：---- Phase 2-4: iterative clustering until ≤ MAX_TOP.。
    current_layer = leaves
    level = 0
    for iteration in range(SKILL_MAX_TREE_ITERATIONS):
        # 说明：说明：Per-iteration gate: caps the wasted LLM cost when the 任务 is。
        # 说明：说明：canceled mid-way through a many-layer clustering run.。
        if ctx.has_canceled_func(ctx.id):
            progress(-1, "skill: task has been canceled")
            return
        if len(current_layer) <= SKILL_MAX_TOP_CLUSTERS:
            break
        progress(
            0.3 + 0.4 * iteration / SKILL_MAX_TREE_ITERATIONS,
            f"skill: clustering layer {level} ({len(current_layer)} nodes)",
        )
        try:
            embeddings = np.asarray([n.vec for n in current_layer])
            n_clusters, labels = raptor.clustering(
                embeddings,
                random_state=0,
                task_id="",
            )
        except Exception:
            logging.exception("skill: clustering failed at level %d", level)
            break
        if n_clusters <= 0 or n_clusters >= len(current_layer):
            # 说明：说明：No reduction → stop to avoid an infinite loop.。
            logging.warning(
                "skill: clustering did not reduce node count (%d → %d); stopping",
                len(current_layer),
                n_clusters,
            )
            break

        cluster_buckets: dict[int, list[SkillNode]] = {}
        for idx, lbl in enumerate(labels):
            cluster_buckets.setdefault(int(lbl), []).append(current_layer[idx])

        async def _summarize_cluster(children: list[SkillNode]) -> Optional[SkillNode]:
            """
            概述：
                异步汇总同一聚类中的技能节点。

            参数：
            - `children`：当前聚类下的子节点列表。

            返回：
                返回与原实现一致的处理结果。

            异常：
                透传底层实现抛出的异常，供调用方按原有控制流处理。
            """
            texts = [c.summary for c in children if c.summary]
            if not texts:
                return None
            try:
                res = await raptor._summarize_texts(texts, callback=None, task_id="")
            except Exception:
                logging.exception("skill: cluster summary failed")
                return None
            if res is None:
                return None
            title, summary_text, vec = res
            merged_doc_ids: list[str] = []
            seen: set[str] = set()
            merged_doc_texts: dict[str, str] = {}
            for c in children:
                for did in c.doc_ids:
                    if did and did not in seen:
                        seen.add(did)
                        merged_doc_ids.append(did)
                merged_doc_texts.update(c.doc_texts)
            return SkillNode(
                level=level + 1,
                label="",
                summary=summary_text or title,
                vec=np.asarray(vec),
                doc_ids=merged_doc_ids,
                doc_texts=merged_doc_texts,
                children=list(children),
                folder_name="",
            )

        parent_results = await asyncio.gather(
            *(_summarize_cluster(children) for children in cluster_buckets.values()),
            return_exceptions=False,
        )
        next_layer = [p for p in parent_results if p is not None]
        if not next_layer:
            logging.warning("skill: no cluster summaries produced at level %d", level)
            break
        current_layer = next_layer
        level += 1

    roots: list[SkillNode] = current_layer

    # ---- Phase 5: label every node (concurrent), then assign folders.。
    all_nodes: list[SkillNode] = []

    def _collect(node: SkillNode) -> None:
        """
        概述：
            执行`_collect`相关逻辑。
        
        参数：
        - `node`：参数 `node`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        all_nodes.append(node)
        for c in node.children:
            _collect(c)

    for r in roots:
        _collect(r)

    progress(0.75, f"skill: labelling {len(all_nodes)} cluster node(s)")
    label_sem = asyncio.Semaphore(SKILL_LABEL_CONCURRENCY)
    labels_out = await asyncio.gather(
        *(label_skill_node_one(n.summary, chat_mdl, label_sem) for n in all_nodes),
        return_exceptions=False,
    )
    for n, lbl in zip(all_nodes, labels_out):
        n.label = lbl or "cluster"

    # Folder naming: roots 获取 ``skill-NN-<label>``; deeper nodes 获取。
    # 说明：这里补充实现背景、兼容性约束或调用约定。
    # children 列表 (mirrors Corpus2Skill's skill_builder).。
    def _assign_folders(node: SkillNode, idx: int, is_root: bool) -> None:
        """
        概述：
            执行`_assign_folders`相关逻辑。
        
        参数：
        - `node`：参数 `node`，含义以当前调用链约定为准。
        - `idx`：参数 `idx`，含义以当前调用链约定为准。
        - `is_root`：布尔开关 `is_root`。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        slug = skill_safe_name(node.label)
        prefix = f"skill-{idx:02d}" if is_root else f"group-{idx:02d}"
        node.folder_name = f"{prefix}-{slug}" if slug else prefix
        for ci, child in enumerate(node.children):
            _assign_folders(child, ci, is_root=False)

    for ri, root in enumerate(roots):
        _assign_folders(root, ri, is_root=True)

    # 说明：说明：最终 gate before the destructive 删除 + bulk insert. This is。
    # 说明：说明：the most important 检查 — without it a late cancel would still。
    # 说明：这里补充实现背景、兼容性约束或调用约定。
    # 说明：说明：full bulk-insert round-trip on 数据 the caller no longer wants.。
    if ctx.has_canceled_func(ctx.id):
        progress(-1, "skill: task has been canceled")
        return

    # 说明：说明：---- Phase 6: 清理 + bulk insert.。
    index = search.index_name(ctx.tenant_id)
    try:
        await thread_pool_exec(
            settings.docStoreConn.delete,
            {"compile_kwd": ["skill", "skill_all"]},
            index,
            ctx.kb_id,
        )
    except Exception:
        logging.debug("skill: prior delete failed; relying on id-upsert")

    rows = [skill_node_es_row(ctx, n) for n in all_nodes]
    rows.append(skill_all_es_row(ctx, roots))
    if not rows:
        progress(1.0, "skill: nothing to persist")
        return

    try:
        await thread_pool_exec(
            settings.docStoreConn.insert,
            rows,
            index,
            ctx.kb_id,
        )
    except Exception:
        logging.exception("skill: bulk insert failed (rows=%d)", len(rows))
        return

    progress(
        1.0,
        f"skill: built {len(roots)} top-level skill(s), {len(all_nodes)} total node(s), {len(leaves)} doc(s)",
    )
