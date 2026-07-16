---

sidebar_position: 1

slug: /deepwiki

sidebar_custom_props: {

categoryIcon: LucideBookOpen

}
---

# 在 DeepWiki 上探索 RAGFlow

DeepWiki 是一个由 AI 生成的、始终保持更新的知识库，用于理解 RAGFlow 的代码库——专为进行辅助开发或深入研究 RAGFlow 内部机制的开发者而设计。

---

:::注意

DeepWiki 上的 RAGFlow 内容由 DeepWiki 维护，而非 RAGFlow 团队维护。其内容可能滞后于最新的官方版本。请始终参考官方的 [RAGFlow 文档](https://ragflow.io/docs/dev/) 和 [源代码](https://github.com/infiniflow/ragflow) 以获取最新信息。

:::

## 什么是 DeepWiki？

DeepWiki 是一个人工智能驱动的工具，它可以自动读取 GitHub 代码库的源代码、测试用例和文档，生成结构化的交互式 Wiki。它能够绘制架构图、模块关系、数据流和设计原理，无需人工编写文档。

## RAGFlow DeepWiki 页面

RAGFlow 项目已收录于：

**[https://deepwiki.com/infiniflow/ragflow](https://deepwiki.com/infiniflow/ragflow)**

## 目标受众

本资源主要面向：

- 希望扩展或定制 RAGFlow 的**辅助开发人员**（例如，添加新的文档解析器、集成新的 LLM 提供程序或修改检索流程）。

- 需要在提交 PR 之前了解特定模块如何融入整体架构的**贡献者**。

- **研究人员和工程师**，希望研究 RAGFlow 的内部设计原则——分块策略、嵌入管道、基于图的检索和代理编排。

:::提示

对于 RAGFlow 的一般用法（配置知识库、运行聊天等），[指南](../guides/) 部分是更好的起点。

:::

## 您可以在 DeepWiki 上找到的内容

| 主题 | 查找内容 |

|---|---|

| **整体架构** | 展示 `api/`、`rag/`、`deepdoc/`、`agent/` 和 `web/` 之间关系的高级组件图 |

| **文档导入管道** | 文件如何从上传 → 解析 (`deepdoc/`) → 分块 → 嵌入 → 存储 |

| **检索管道** |查询的处理方式、混合搜索（关键词 + 向量）的工作原理以及重排序的应用方式 |

| **代理框架** | `agent/` 如何协调多步骤推理、工具调用和内存管理 |

| **LLM / 嵌入抽象** | `rag/llm/` 如何将不同的模型提供程序封装在一个统一的接口之后 |

| **API 层** | `api/apps/` 蓝图路由如何映射到内部服务调用 |

## 将 DeepWiki 与本地开发结合使用

当您修改代码库时，DeepWiki 可以帮助您快速解答以下问题：

- *“任务执行的入口点在哪里？”*

- *“哪个类负责 PDF 页面分割？”*

- *“知识图谱检索与密集向量路径有何不同？”*

您还可以使用 DeepWiki 内置的聊天界面，以自然语言向其提问——它会根据实际源代码给出答案。

## 保持 wiki 内容最新

当上游 `main` 分支更新时，DeepWiki 会自动重新索引代码库。如果您发现索引内容落后于最新版本，可以从 DeepWiki 页面手动触发重新索引。

## 相关资源

- [从源代码启动服务](./launch_ragflow_from_source.md) — 设置本地 RAGFlow 开发环境。

- [构建 RAGFlow Docker 镜像](./build_docker_image.mdx) — 代码更改后构建自定义镜像。

- [贡献指南](./contributing.md) — 了解代码库后如何提交 PR。