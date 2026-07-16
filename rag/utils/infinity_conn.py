#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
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
  封装 `infinity_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`InfinityConnection`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import re
import json
import copy
from infinity.common import InfinityException, SortType
from infinity.errors import ErrorCode
from common.decorator import singleton
import pandas as pd
from common.constants import PAGERANK_FLD, TAG_FLD
from common.doc_store.doc_store_base import MatchExpr, MatchTextExpr, MatchDenseExpr, FusionExpr, OrderByExpr
from common.doc_store.infinity_conn_base import InfinityConnectionBase


@singleton
class InfinityConnection(InfinityConnectionBase):
    """
    概述：
        封装类 `InfinityConnection` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：`InfinityConnectionBase`
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    @staticmethod
    def field_keyword(field_name: str):
        # 说明：Treat "*_kwd" tag-like columns as 关键词 列表 except knowledge_graph_kwd; source_id is also keyword-like.。
        """
        概述：
            执行`InfinityConnection.field_keyword`相关逻辑。
        
        参数：
        - `field_name`：参数 `field_name`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if field_name == "source_id" or (field_name.endswith("_kwd") and field_name not in ["knowledge_graph_kwd", "docnm_kwd", "important_kwd", "question_kwd"]):
            return True
        return False

    def convert_select_fields(self, output_fields: list[str]) -> list[str]:
        """
        概述：
            执行`InfinityConnection.convert_select_fields`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `output_fields`：参数 `output_fields`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        need_empty_count = "important_kwd" in output_fields
        for i, field in enumerate(output_fields):
            if field in ["docnm_kwd", "title_tks", "title_sm_tks"]:
                output_fields[i] = "docnm"
            elif field in ["important_kwd", "important_tks"]:
                output_fields[i] = "important_keywords"
            elif field in ["question_kwd", "question_tks"]:
                output_fields[i] = "questions"
            elif field in ["content_with_weight", "content_ltks", "content_sm_ltks"]:
                output_fields[i] = "content"
            elif field in ["authors_tks", "authors_sm_tks"]:
                output_fields[i] = "authors"
        if need_empty_count and "important_kwd_empty_count" not in output_fields:
            output_fields.append("important_kwd_empty_count")
        return list(set(output_fields))

    @staticmethod
    def convert_matching_field(field_weight_str: str) -> str:
        """
        概述：
            执行`InfinityConnection.convert_matching_field`相关逻辑。
        
        参数：
        - `field_weight_str`：参数 `field_weight_str`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        tokens = field_weight_str.split("^")
        field = tokens[0]
        if field == "docnm_kwd" or field == "title_tks":
            field = "docnm@ft_docnm_rag_coarse"
        elif field == "title_sm_tks":
            field = "docnm@ft_docnm_rag_fine"
        elif field == "important_kwd":
            field = "important_keywords@ft_important_keywords_rag_coarse"
        elif field == "important_tks":
            field = "important_keywords@ft_important_keywords_rag_fine"
        elif field == "question_kwd":
            field = "questions@ft_questions_rag_coarse"
        elif field == "question_tks":
            field = "questions@ft_questions_rag_fine"
        elif field == "content_with_weight" or field == "content_ltks":
            field = "content@ft_content_rag_coarse"
        elif field == "content_sm_ltks":
            field = "content@ft_content_rag_fine"
        elif field == "authors_tks":
            field = "authors@ft_authors_rag_coarse"
        elif field == "authors_sm_tks":
            field = "authors@ft_authors_rag_fine"
        elif field == "tag_kwd":
            field = "tag_kwd@ft_tag_kwd_whitespace__"
        tokens[0] = field
        return "^".join(tokens)

    """
    CRUD operations
    """

    def search(
        self,
        select_fields: list[str],
        highlight_fields: list[str],
        condition: dict,
        match_expressions: list[MatchExpr],
        order_by: OrderByExpr,
        offset: int,
        limit: int,
        index_names: str | list[str],
        knowledgebase_ids: list[str],
        agg_fields: list[str] | None = None,
        rank_feature: dict | None = None,
    ) -> tuple[pd.DataFrame, int]:
        """
        概述：
            执行`InfinityConnection.search`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `select_fields`：需要读取的字段列表。
        - `highlight_fields`：需要高亮的字段列表。
        - `condition`：查询或筛选条件。
        - `match_expressions`：匹配表达式列表。
        - `order_by`：排序表达式。
        - `offset`：结果偏移量。
        - `limit`：结果上限。
        - `index_names`：参数 `index_names`，含义以当前调用链约定为准。
        - `knowledgebase_ids`：`knowledgebase_ids` 对应的标识符列表。
        - `agg_fields`：参数 `agg_fields`，含义以当前调用链约定为准。
        - `rank_feature`：参数 `rank_feature`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if isinstance(index_names, str):
            index_names = index_names.split(",")
        assert isinstance(index_names, list) and len(index_names) > 0
        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            df_list = list()
            table_list = list()
            output = select_fields.copy()
            output = self.convert_select_fields(output)
            if agg_fields is None:
                agg_fields = []
            for essential_field in ["id"] + agg_fields:
                if essential_field not in output:
                    output.append(essential_field)
            score_func = ""
            score_column = ""
            for matchExpr in match_expressions:
                if isinstance(matchExpr, MatchTextExpr):
                    score_func = "score()"
                    score_column = "SCORE"
                    break
            if not score_func:
                for matchExpr in match_expressions:
                    if isinstance(matchExpr, MatchDenseExpr):
                        score_func = "similarity()"
                        score_column = "SIMILARITY"
                        break
            if match_expressions:
                if score_func and score_func not in output:
                    output.append(score_func)
                if PAGERANK_FLD not in output:
                    output.append(PAGERANK_FLD)
            output = [f for f in output if f and f != "_score"]
            if limit <= 0:
                # Elasticsearch 的默认限制是 10000。
                limit = 10000

            # 准备所有表共用的表达式。
            filter_cond = None
            filter_fulltext = ""
            if condition:
                # 对于元数据表（`ragflow_doc_meta_`），保留 `kb_id` 过滤。
                # 对于分块表，按知识库分表，因此移除 `kb_id` 过滤。
                is_meta_table = any(indexName.startswith("ragflow_doc_meta_") for indexName in index_names)
                if not is_meta_table:
                    condition = {k: v for k, v in condition.items() if k != "kb_id"}

                table_found = False
                for indexName in index_names:
                    if indexName.startswith("ragflow_doc_meta_"):
                        table_names_to_search = [indexName]
                    else:
                        table_names_to_search = [f"{indexName}_{kb_id}" for kb_id in knowledgebase_ids]
                    for table_name in table_names_to_search:
                        try:
                            filter_cond = self.equivalent_condition_to_str(condition, db_instance.get_table(table_name))
                            table_found = True
                            break
                        except Exception:
                            pass
                    if table_found:
                        break
                if not table_found:
                    self.logger.error(f"No valid tables found for indexNames {index_names} and knowledgebaseIds {knowledgebase_ids}")
                    return pd.DataFrame(), 0

            for matchExpr in match_expressions:
                if isinstance(matchExpr, MatchTextExpr):
                    if filter_cond and "filter" not in matchExpr.extra_options:
                        matchExpr.extra_options.update({"filter": filter_cond})
                    matchExpr.fields = [self.convert_matching_field(field) for field in matchExpr.fields]
                    fields = ",".join(matchExpr.fields)
                    filter_fulltext = f"filter_fulltext('{fields}', '{matchExpr.matching_text}')"
                    if filter_cond:
                        filter_fulltext = f"({filter_cond}) AND {filter_fulltext}"
                    minimum_should_match = matchExpr.extra_options.get("minimum_should_match", 0.0)
                    if isinstance(minimum_should_match, float):
                        str_minimum_should_match = str(int(minimum_should_match * 100)) + "%"
                        matchExpr.extra_options["minimum_should_match"] = str_minimum_should_match

                    # 补充 `rank_feature` 支持。
                    if rank_feature and "rank_features" not in matchExpr.extra_options:
                        # 把 `rank_feature` 字典转换成 Infinity 需要的 `rank_features` 字符串格式。
                        # 格式为：`field^feature_name^weight,field^feature_name^weight`。
                        rank_features_list = []
                        for feature_name, weight in rank_feature.items():
                            # 使用 `TAG_FLD` 作为承载排序特征的字段。
                            rank_features_list.append(f"{TAG_FLD}^{feature_name}^{weight}")
                        if rank_features_list:
                            matchExpr.extra_options["rank_features"] = ",".join(rank_features_list)

                    for k, v in matchExpr.extra_options.items():
                        if not isinstance(v, str):
                            matchExpr.extra_options[k] = str(v)
                    self.logger.debug(f"INFINITY search MatchTextExpr: {json.dumps(matchExpr.__dict__)}")
                elif isinstance(matchExpr, MatchDenseExpr):
                    if filter_fulltext and "filter" not in matchExpr.extra_options:
                        matchExpr.extra_options.update({"filter": filter_fulltext})
                    for k, v in matchExpr.extra_options.items():
                        if not isinstance(v, str):
                            matchExpr.extra_options[k] = str(v)
                    similarity = matchExpr.extra_options.get("similarity")
                    if similarity:
                        matchExpr.extra_options["threshold"] = similarity
                        del matchExpr.extra_options["similarity"]
                    self.logger.debug(f"INFINITY search MatchDenseExpr: {json.dumps(matchExpr.__dict__)}")
                elif isinstance(matchExpr, FusionExpr):
                    if matchExpr.method == "weighted_sum":
                        # 默认值是 `minmax`，它会让最后一条文档得到 0 分。
                        matchExpr.fusion_params["normalize"] = "atan"
                    self.logger.debug(f"INFINITY search FusionExpr: {json.dumps(matchExpr.__dict__)}")

            order_by_expr_list = list()
            if order_by.fields:
                for order_field in order_by.fields:
                    if order_field[1] == 0:
                        order_by_expr_list.append((order_field[0], SortType.Asc))
                    else:
                        order_by_expr_list.append((order_field[0], SortType.Desc))

            total_hits_count = 0
            # 分散查询多个表并汇总结果。
            for indexName in index_names:
                if indexName.startswith("ragflow_doc_meta_"):
                    table_names_to_search = [indexName]
                else:
                    table_names_to_search = [f"{indexName}_{kb_id}" for kb_id in knowledgebase_ids]
                for table_name in table_names_to_search:
                    try:
                        table_instance = db_instance.get_table(table_name)
                    except Exception:
                        continue
                    table_list.append(table_name)
                    builder = table_instance.output(output)
                    if len(match_expressions) > 0:
                        for matchExpr in match_expressions:
                            if isinstance(matchExpr, MatchTextExpr):
                                fields = ",".join(matchExpr.fields)
                                self.logger.info(f"INFINITY search match_text: {matchExpr.matching_text}")
                                builder = builder.match_text(
                                    fields,
                                    matchExpr.matching_text,
                                    matchExpr.topn,
                                    matchExpr.extra_options.copy(),
                                )
                            elif isinstance(matchExpr, MatchDenseExpr):
                                builder = builder.match_dense(
                                    matchExpr.vector_column_name,
                                    matchExpr.embedding_data,
                                    matchExpr.embedding_data_type,
                                    matchExpr.distance_type,
                                    matchExpr.topn,
                                    matchExpr.extra_options.copy(),
                                )
                            elif isinstance(matchExpr, FusionExpr):
                                builder = builder.fusion(matchExpr.method, matchExpr.topn, matchExpr.fusion_params)
                    else:
                        if filter_cond and len(filter_cond) > 0:
                            builder.filter(filter_cond)
                    if order_by.fields:
                        builder.sort(order_by_expr_list)
                    builder.offset(offset).limit(limit)
                    kb_res, extra_result = builder.option({"total_hits_count": True}).to_df()
                    if extra_result:
                        total_hits_count += int(extra_result["total_hits_count"])
                    self.logger.debug(f"INFINITY search table: {str(table_name)}, result: {str(kb_res)}")
                    df_list.append(kb_res)
            res = self.concat_dataframes(df_list, output)
            if match_expressions and score_column:
                res["_score"] = res[score_column] + res[PAGERANK_FLD]
                res = res.sort_values(by="_score", ascending=False).reset_index(drop=True)
                res = res.head(limit)
            self.logger.debug(f"INFINITY search final result: {str(res)}")
            return res, total_hits_count
        finally:
            self.connPool.release_conn(inf_conn)

    def get(self, chunk_id: str, index_name: str, knowledgebase_ids: list[str]) -> dict | None:
        """
        概述：
            执行`InfinityConnection.get`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunk_id`：`chunk_id` 对应的标识符。
        - `index_name`：索引名称。
        - `knowledgebase_ids`：`knowledgebase_ids` 对应的标识符列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            df_list = list()
            assert isinstance(knowledgebase_ids, list)
            table_list = list()
            if not knowledgebase_ids:
                self.logger.warning("INFINITY get called with empty knowledgebase_ids for index %s", index_name)
                return None
            table_names_to_search = [f"{index_name}_{kb_id}" for kb_id in knowledgebase_ids if kb_id]
            if not table_names_to_search:
                self.logger.warning("INFINITY get has only blank knowledgebase_ids for index %s", index_name)
                return None
            for table_name in table_names_to_search:
                table_list.append(table_name)
                try:
                    table_instance = db_instance.get_table(table_name)
                except Exception:
                    self.logger.warning(f"Table not found: {table_name}, this dataset isn't created in Infinity. Maybe it is created in other document engine.")
                    continue
                kb_res, _ = table_instance.output(["*"]).filter(f"id = '{chunk_id}'").to_df()
                self.logger.debug(f"INFINITY get table: {str(table_list)}, result: {str(kb_res)}")
                df_list.append(kb_res)
        finally:
            self.connPool.release_conn(inf_conn)
        res = self.concat_dataframes(df_list, ["id"])
        fields = set(res.columns.tolist())
        for field in [
            "docnm_kwd",
            "title_tks",
            "title_sm_tks",
            "important_kwd",
            "important_tks",
            "question_kwd",
            "question_tks",
            "content_with_weight",
            "content_ltks",
            "content_sm_ltks",
            "authors_tks",
            "authors_sm_tks",
        ]:
            fields.add(field)
        res_fields = self.get_fields(res, list(fields))
        chunk = res_fields.get(chunk_id, None)
        if chunk is not None:
            chunk["id"] = chunk_id
        return chunk

    def insert(self, documents: list[dict], index_name: str, knowledgebase_id: str = None) -> list[str]:
        """
        概述：
            执行`InfinityConnection.insert`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `documents`：参数 `documents`，含义以当前调用链约定为准。
        - `index_name`：索引名称。
        - `knowledgebase_id`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            if index_name.startswith("ragflow_doc_meta_"):
                table_name = index_name
            else:
                table_name = f"{index_name}_{knowledgebase_id}"
            try:
                table_instance = db_instance.get_table(table_name)
            except InfinityException as e:
                # 说明：src/common/status.cppm, kTableNotExist = 3022。
                if e.error_code != ErrorCode.TABLE_NOT_EXIST:
                    raise
                vector_size = 0
                patt = re.compile(r"q_(?P<vector_size>\d+)_vec")
                for k in documents[0].keys():
                    m = patt.match(k)
                    if m:
                        vector_size = int(m.group("vector_size"))
                        break
                if vector_size == 0:
                    raise ValueError("Cannot infer vector size from documents")

                # 确定parser_id from 文档 structure。
                # 说明：表 parser 文档s have '分块_data' 字段。
                parser_id = None
                if "chunk_data" in documents[0] and isinstance(documents[0].get("chunk_data"), dict):
                    from common.constants import ParserType

                    parser_id = ParserType.TABLE.value
                    self.logger.debug("Detected TABLE parser from document structure")

                # 回退: 创建 表 with base schema (shouldn't normally happen as init_kb() creates it)
                self.logger.debug(f"Fallback: Creating table {table_name} with base schema, parser_id: {parser_id}")
                self.create_idx(index_name, knowledgebase_id, vector_size, parser_id)
                table_instance = db_instance.get_table(table_name)

            # 说明：嵌入 字段 can't have a 默认 value....。
            embedding_clmns = []
            clmns = table_instance.show_columns().rows()
            for n, ty, _, _ in clmns:
                r = re.search(r"Embedding\([a-z]+,([0-9]+)\)", ty)
                if not r:
                    continue
                embedding_clmns.append((n, int(r.group(1))))

            docs = copy.deepcopy(documents)
            for d in docs:
                assert "_id" not in d
                assert "id" in d
                for k, v in list(d.items()):
                    if k == "docnm_kwd":
                        d["docnm"] = v
                    elif k == "title_kwd":
                        if not d.get("docnm_kwd"):
                            d["docnm"] = self.list2str(v)
                    elif k == "title_sm_tks":
                        if not d.get("docnm_kwd"):
                            d["docnm"] = self.list2str(v)
                    elif k == "important_kwd":
                        if isinstance(v, list):
                            empty_count = sum(1 for kw in v if kw == "")
                            tokens = [kw for kw in v if kw != ""]
                            d["important_keywords"] = self.list2str(tokens, ",")
                            d["important_kwd_empty_count"] = empty_count
                        else:
                            d["important_keywords"] = self.list2str(v, ",")
                    elif k == "important_tks":
                        if not d.get("important_kwd"):
                            d["important_keywords"] = v
                    elif k == "content_with_weight":
                        d["content"] = v
                    elif k == "content_ltks":
                        if not d.get("content_with_weight"):
                            d["content"] = v
                    elif k == "content_sm_ltks":
                        if not d.get("content_with_weight"):
                            d["content"] = v
                    elif k == "authors_tks":
                        d["authors"] = v
                    elif k == "authors_sm_tks":
                        if not d.get("authors_tks"):
                            d["authors"] = v
                    elif k == "question_kwd":
                        d["questions"] = self.list2str(v, "\n")
                    elif k == "question_tks":
                        if not d.get("question_kwd"):
                            d["questions"] = self.list2str(v)
                    elif self.field_keyword(k):
                        if isinstance(v, list):
                            d[k] = "###".join(v)
                        else:
                            d[k] = v
                    elif re.search(r"_feas$", k):
                        d[k] = json.dumps(v)
                    elif k == "chunk_data":
                        # 说明：Convert 数据 字典 to JSON 字符串 for 存储。
                        if isinstance(v, dict):
                            d[k] = json.dumps(v)
                        else:
                            d[k] = v
                    elif k == "extra":
                        # RAPTOR writes {"raptor_method": ...} as a 字典; Infinity's。
                        # 说明：这里补充实现背景、兼容性约束或调用约定。
                        # 说明：这里补充 RAPTOR 层级、聚类流程或旧数据兼容约束。
                        # both 字典 and JSON-string. 其他 backends (OceanBase JSON。
                        # column, ES/OpenSearch) keep 字典 shape — this is Infinity-only.。
                        if isinstance(v, dict):
                            d[k] = json.dumps(v)
                        else:
                            d[k] = v if v else ""
                    elif k == "kb_id":
                        if isinstance(d[k], list):
                            d[k] = d[k][0]  # since d[k] is a 列表, but we need a str。
                    elif k == "position_int":
                        assert isinstance(v, list)
                        arr = [num for row in v for num in row]
                        d[k] = "_".join(f"{num:08x}" for num in arr)
                    elif k in ["page_num_int", "top_int"]:
                        assert isinstance(v, list)
                        d[k] = "_".join(f"{num:08x}" for num in v)
                    elif k == "meta_fields":
                        if isinstance(v, dict):
                            d[k] = json.dumps(v, ensure_ascii=False)
                        else:
                            d[k] = v if v else "{}"
                    else:
                        d[k] = v
                for k in [
                    "docnm_kwd",
                    "title_tks",
                    "title_sm_tks",
                    "important_kwd",
                    "important_tks",
                    "content_with_weight",
                    "content_ltks",
                    "content_sm_ltks",
                    "authors_tks",
                    "authors_sm_tks",
                    "question_kwd",
                    "question_tks",
                ]:
                    if k in d:
                        del d[k]

                for n, vs in embedding_clmns:
                    if n in d:
                        continue
                    d[n] = [0] * vs
            ids = ["'{}'".format(d["id"]) for d in docs]
            str_ids = ", ".join(ids)
            str_filter = f"id IN ({str_ids})"
            table_instance.delete(str_filter)
            # 说明：for 文档 in 文档s:。
            # logger.info(f"插入 position_int: {文档['position_int']}")
            # logger.info(f"InfinityConnection.insert {json.dumps(文档s)}")
            table_instance.insert(docs)
        finally:
            self.connPool.release_conn(inf_conn)
        self.logger.debug(f"INFINITY inserted into {table_name} {str_ids}.")
        return []

    def update(self, condition: dict, new_value: dict, index_name: str, knowledgebase_id: str) -> bool:
        # 说明：if 'position_int' in newValue:。
        # logger.info(f"更新 position_int: {newValue['position_int']}")
        """
        概述：
            执行`InfinityConnection.update`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `condition`：查询或筛选条件。
        - `new_value`：需要写入的新值。
        - `index_name`：索引名称。
        - `knowledgebase_id`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            if index_name.startswith("ragflow_doc_meta_"):
                table_name = index_name
            else:
                table_name = f"{index_name}_{knowledgebase_id}"
            try:
                table_instance = db_instance.get_table(table_name)
            except InfinityException as e:
                # 说明：src/common/status.cppm, kTableNotExist = 3022。
                if e.error_code == ErrorCode.TABLE_NOT_EXIST:
                    self.logger.warning(f"Table {table_name} does not exist, skipping update.")
                    return False
                raise
            # 说明：if "存在" in condition:。
            # del condition["存在"]

            clmns = {}
            if table_instance:
                for n, ty, de, _ in table_instance.show_columns().rows():
                    clmns[n] = (ty, de)
            filter = self.equivalent_condition_to_str(condition, table_instance)
            removeValue = {}
            for k, v in list(new_value.items()):
                if k == "docnm_kwd":
                    new_value["docnm"] = self.list2str(v)
                elif k == "title_kwd":
                    if not new_value.get("docnm_kwd"):
                        new_value["docnm"] = self.list2str(v)
                elif k == "title_sm_tks":
                    if not new_value.get("docnm_kwd"):
                        new_value["docnm"] = v
                elif k == "important_kwd":
                    if isinstance(v, list):
                        empty_count = sum(1 for kw in v if kw == "")
                        tokens = [kw for kw in v if kw != ""]
                        new_value["important_keywords"] = self.list2str(tokens, ",")
                        new_value["important_kwd_empty_count"] = empty_count
                    else:
                        new_value["important_keywords"] = self.list2str(v, ",")
                elif k == "important_tks":
                    if not new_value.get("important_kwd"):
                        new_value["important_keywords"] = v
                elif k == "content_with_weight":
                    new_value["content"] = v
                elif k == "content_ltks":
                    if not new_value.get("content_with_weight"):
                        new_value["content"] = v
                elif k == "content_sm_ltks":
                    if not new_value.get("content_with_weight"):
                        new_value["content"] = v
                elif k == "authors_tks":
                    new_value["authors"] = v
                elif k == "authors_sm_tks":
                    if not new_value.get("authors_tks"):
                        new_value["authors"] = v
                elif k == "question_kwd":
                    new_value["questions"] = "\n".join(v)
                elif k == "question_tks":
                    if not new_value.get("question_kwd"):
                        new_value["questions"] = self.list2str(v)
                elif self.field_keyword(k):
                    if isinstance(v, list):
                        new_value[k] = "###".join(v)
                    else:
                        new_value[k] = v
                elif re.search(r"_feas$", k):
                    new_value[k] = json.dumps(v)
                elif k == "kb_id":
                    if isinstance(new_value[k], list):
                        new_value[k] = new_value[k][0]  # since d[k] is a 列表, but we need a str。
                elif k == "position_int":
                    assert isinstance(v, list)
                    arr = [num for row in v for num in row]
                    new_value[k] = "_".join(f"{num:08x}" for num in arr)
                elif k in ["page_num_int", "top_int"]:
                    assert isinstance(v, list)
                    new_value[k] = "_".join(f"{num:08x}" for num in v)
                elif k == "remove":
                    if isinstance(v, str):
                        assert v in clmns, f"'{v}' should be in '{clmns}'."
                        ty, de = clmns[v]
                        if ty.lower().find("cha"):
                            if not de:
                                de = ""
                        new_value[v] = de
                    else:
                        for kk, vv in v.items():
                            removeValue[kk] = vv
                        del new_value[k]
                else:
                    new_value[k] = v
            for k in [
                "docnm_kwd",
                "title_tks",
                "title_sm_tks",
                "important_kwd",
                "important_tks",
                "content_with_weight",
                "content_ltks",
                "content_sm_ltks",
                "authors_tks",
                "authors_sm_tks",
                "question_kwd",
                "question_tks",
            ]:
                if k in new_value:
                    del new_value[k]

            remove_opt = {}  # 说明：这里补充实现背景、兼容性约束或调用约定。
            if removeValue:
                col_to_remove = list(removeValue.keys())
                row_to_opt = table_instance.output(col_to_remove + ["id"]).filter(filter).to_df()
                self.logger.debug(f"INFINITY search table {str(table_name)}, filter {filter}, result: {str(row_to_opt[0])}")
                row_to_opt = self.get_fields(row_to_opt, col_to_remove)
                for id, old_v in row_to_opt.items():
                    for k, remove_v in removeValue.items():
                        if remove_v in old_v[k]:
                            new_v = old_v[k].copy()
                            new_v.remove(remove_v)
                            kv_key = json.dumps([k, new_v])
                            if kv_key not in remove_opt:
                                remove_opt[kv_key] = [id]
                            else:
                                remove_opt[kv_key].append(id)

            self.logger.debug(f"INFINITY update table {table_name}, filter {filter}, newValue {new_value}.")
            for update_kv, ids in remove_opt.items():
                k, v = json.loads(update_kv)
                table_instance.update(filter + " AND id in ({0})".format(",".join([f"'{id}'" for id in ids])), {k: "###".join(v)})

            table_instance.update(filter, new_value)
        finally:
            self.connPool.release_conn(inf_conn)
        return True

    def adjust_chunk_pagerank_fea(
        self,
        chunk_id: str,
        index_name: str,
        knowledgebase_id: str,
        delta: int,
        min_weight: int,
        max_weight: int,
        row_id: int | None = None,
        max_retries: int = 2,
    ) -> bool:
        """
        概述：
            调整`InfinityConnection.adjust_chunk_pagerank_fea`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunk_id`：`chunk_id` 对应的标识符。
        - `index_name`：索引名称。
        - `knowledgebase_id`：知识库 ID。
        - `delta`：参数 `delta`，含义以当前调用链约定为准。
        - `min_weight`：参数 `min_weight`，含义以当前调用链约定为准。
        - `max_weight`：参数 `max_weight`，含义以当前调用链约定为准。
        - `row_id`：`row_id` 对应的标识符。
        - `max_retries`：参数 `max_retries`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        table_name = f"{index_name}_{knowledgebase_id}"
        for attempt in range(max_retries + 1):
            inf_conn = self.connPool.get_conn()
            try:
                db_instance = inf_conn.get_database(self.dbName)
                table_instance = db_instance.get_table(table_name)

                if row_id is None:
                    df, _ = table_instance.output([PAGERANK_FLD, "row_id()"]).filter(f"id = '{chunk_id}'").to_df()
                    if df.empty:
                        self.logger.warning(
                            "adjust_chunk_pagerank_fea: chunk %s not found in %s",
                            chunk_id,
                            table_name,
                        )
                        return False
                    current_weight = int(float(df[PAGERANK_FLD].iloc[0] or 0))
                    row_id = int(df["row_id"].iloc[0])
                else:
                    df, _ = table_instance.output([PAGERANK_FLD]).filter(f"id = '{chunk_id}'").to_df()
                    if df.empty:
                        return False
                    current_weight = int(float(df[PAGERANK_FLD].iloc[0] or 0))

                new_weight = max(min_weight, min(max_weight, current_weight + delta))

                table_instance.update(
                    f"_row_id = {row_id}",
                    {PAGERANK_FLD: new_weight},
                )
                self.logger.info(
                    "adjust_chunk_pagerank_fea(chunk=%s, table=%s): %s -> %s via row_id=%s",
                    chunk_id,
                    table_name,
                    current_weight,
                    new_weight,
                    row_id,
                )
                return True

            except InfinityException as e:
                if attempt < max_retries:
                    self.logger.warning(
                        "adjust_chunk_pagerank_fea stale row_id=%s for chunk %s (attempt %s/%s): %s",
                        row_id,
                        chunk_id,
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    row_id = None
                    continue
                self.logger.error(
                    "adjust_chunk_pagerank_fea failed for chunk %s after %s attempts: %s",
                    chunk_id,
                    max_retries + 1,
                    e,
                )
                return False
            except Exception as e:
                self.logger.error(
                    "adjust_chunk_pagerank_fea error for chunk %s: %s",
                    chunk_id,
                    e,
                )
                return False
            finally:
                self.connPool.release_conn(inf_conn)
        return False

    """
    Helper functions for search result
    """

    def get_fields(self, res: tuple[pd.DataFrame, int] | pd.DataFrame, fields: list[str]) -> dict[str, dict]:
        """
        概述：
            获取`InfinityConnection.get_fields`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `fields`：参数 `fields`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if isinstance(res, tuple):
            res = res[0]
        if not fields:
            return {}
        fields_all = fields.copy()
        fields_all.append("id")
        fields_all = set(fields_all)
        if "docnm" in res.columns:
            for field in ["docnm_kwd", "title_tks", "title_sm_tks"]:
                if field in fields_all:
                    res[field] = res["docnm"]
        if "important_keywords" in res.columns:
            if "important_kwd" in fields_all:
                if "important_kwd_empty_count" in res.columns:
                    base = res["important_keywords"].apply(lambda raw: raw.split(",") if raw else [])
                    counts = res["important_kwd_empty_count"].fillna(0).astype(int)
                    res["important_kwd"] = [tokens + [""] * empty_count for tokens, empty_count in zip(base.tolist(), counts.tolist())]
                else:
                    res["important_kwd"] = res["important_keywords"].apply(lambda v: v.split(",") if v else [])
            if "important_tks" in fields_all:
                res["important_tks"] = res["important_keywords"]
        if "questions" in res.columns:
            if "question_kwd" in fields_all:
                res["question_kwd"] = res["questions"].apply(lambda v: v.splitlines())
            if "question_tks" in fields_all:
                res["question_tks"] = res["questions"]
        if "content" in res.columns:
            for field in ["content_with_weight", "content_ltks", "content_sm_ltks"]:
                if field in fields_all:
                    res[field] = res["content"]
        if "authors" in res.columns:
            for field in ["authors_tks", "authors_sm_tks"]:
                if field in fields_all:
                    res[field] = res["authors"]

        column_map = {col.lower(): col for col in res.columns}
        # 说明：这里说明 Infinity 返回列名与本地字段名之间的映射关系。
        if "row_id()" in fields_all and "row_id" in column_map:
            column_map["row_id()"] = column_map["row_id"]
        matched_columns = {column_map[col.lower()]: col for col in fields_all if col.lower() in column_map}
        none_columns = [col for col in fields_all if col.lower() not in column_map]

        res2 = res[matched_columns.keys()]
        res2 = res2.rename(columns=matched_columns)
        res2.drop_duplicates(subset=["id"], inplace=True)

        for column in list(res2.columns):
            k = column.lower()
            if self.field_keyword(k):
                res2[column] = res2[column].apply(lambda v: [kwd for kwd in v.split("###") if kwd])
            elif re.search(r"_feas$", k):
                res2[column] = res2[column].apply(lambda v: json.loads(v) if v else {})
            elif k == "chunk_data":
                # 说明：解析JSON 数据 back to 字典 for 表 parser 字段。
                res2[column] = res2[column].apply(lambda v: json.loads(v) if v and isinstance(v, str) else v)
            elif k == "position_int":

                def to_position_int(v):
                    """
                    概述：
                        把位置字段从压缩字符串还原成整数坐标列表。

                    参数：
                    - `v`：原始位置字符串。

                    返回：
                        返回与原实现一致的处理结果。

                    异常：
                        透传底层实现抛出的异常，供调用方按原有控制流处理。
                    """
                    if v:
                        arr = [int(hex_val, 16) for hex_val in v.split("_")]
                        v = [arr[i : i + 5] for i in range(0, len(arr), 5)]
                    else:
                        v = []
                    return v

                res2[column] = res2[column].apply(to_position_int)
            elif k in ["page_num_int", "top_int"]:
                res2[column] = res2[column].apply(lambda v: [int(hex_val, 16) for hex_val in v.split("_")] if v else [])
            else:
                pass
        for column in ["docnm", "important_keywords", "questions", "content", "authors"]:
            if column in res2:
                del res2[column]
        for column in none_columns:
            res2[column] = None

        return res2.set_index("id").to_dict(orient="index")
