# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License
"""
================================================================================
功能概述：负责通用 GraphRAG 流程中的抽取、索引、社区或提示词能力。
================================================================================

【这个文件是干什么的？】
  功能概述：负责通用 GraphRAG 流程中的抽取、索引、社区或提示词能力。
  核心流程：主要流程围绕知识图谱抽取、图后处理、社区报告或对应提示词展开。
  关键对象：关键对象通常包括 `entity_embedding` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from typing import Any
import numpy as np
import networkx as nx
from dataclasses import dataclass
from rag.graphrag.general.leiden import stable_largest_connected_component
import graspologic as gc


@dataclass
class NodeEmbeddings:
    """封装 节点、embeddings 相关能力，作为当前模块的核心对象之一。"""

    nodes: list[str]
    embeddings: np.ndarray


def embed_node2vec(
    graph: nx.Graph | nx.DiGraph,
    dimensions: int = 1536,
    num_walks: int = 10,
    walk_length: int = 40,
    window_size: int = 2,
    iterations: int = 3,
    random_seed: int = 86,
) -> NodeEmbeddings:
    """处理 `embed_node2vec` 的内部逻辑，围绕 向量、node2vec 完成当前步骤需要的转换或编排。"""
    # 说明：generate embedding
    lcc_tensors = gc.embed.node2vec_embed(  # 说明：type: ignore
        graph=graph,
        dimensions=dimensions,
        window_size=window_size,
        iterations=iterations,
        num_walks=num_walks,
        walk_length=walk_length,
        random_seed=random_seed,
    )
    return NodeEmbeddings(embeddings=lcc_tensors[0], nodes=lcc_tensors[1])


def run(graph: nx.Graph, args: dict[str, Any]) -> dict:
    """处理 `run` 的内部逻辑，围绕 run 完成当前步骤需要的转换或编排。"""
    if args.get("use_lcc", True):
        graph = stable_largest_connected_component(graph)

    # 说明：create graph embedding using node2vec
    embeddings = embed_node2vec(
        graph=graph,
        dimensions=args.get("dimensions", 1536),
        num_walks=args.get("num_walks", 10),
        walk_length=args.get("walk_length", 40),
        window_size=args.get("window_size", 2),
        iterations=args.get("iterations", 3),
        random_seed=args.get("random_seed", 86),
    )

    pairs = zip(embeddings.nodes, embeddings.embeddings.tolist(), strict=True)
    sorted_pairs = sorted(pairs, key=lambda x: x[0])

    return dict(sorted_pairs)
