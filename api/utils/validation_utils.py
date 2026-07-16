#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
请求参数校验模型（Pydantic）与 JSON/Query 解析助手
================================================================================

【这个文件是干什么的？】
  为开放 API / REST 接口提供「入参校验」：
    - validate_and_parse_json_request / validate_and_parse_request_args：
      从 HTTP 请求拿出 JSON 或 Query，用 Pydantic 模型校验后返回 dict；
    - 大量 XxxReq 类：定义创建数据集、更新文档、删文件等接口允许的字段与取值范围；
    - 若干 validator：UUID1、文档名、分块方法等业务规则。

【在项目中的角色】
  - RESTful API（尤其 datasets/documents/files）在业务逻辑前先过这里，拒绝脏数据。

【几个初学者需要知道的概念】
  - Pydantic BaseModel：声明字段类型后，非法值会 ValidationError。
  - extra=\"forbid\"：请求多传未知字段会直接失败（防止静默忽略 typo）。
  - Annotated + Field：同时写类型、默认值、大小限制、文档说明。
  - UUID1：RAGFlow 业务主键常使用版本 1 的 UUID（与随机 UUID4 不同）。

【谁调用它？】
  - `api/apps/restful_apis/` 下的 dataset / document / file 等接口。
================================================================================
"""
import logging
import math
import pathlib
import re
from collections import Counter
import string
from typing import Annotated, Any, Literal
from uuid import UUID

from quart import Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator, ValidationInfo
from pydantic_core import PydanticCustomError
from werkzeug.exceptions import BadRequest, UnsupportedMediaType

from api.constants import DATASET_NAME_LIMIT, FILE_NAME_LEN_LIMIT
from api.db import FileType
from api.utils.pagination_utils import validate_rest_api_page_size
from common.constants import RetCode


async def validate_and_parse_json_request(
    request: Request, validator: type[BaseModel], *, extras: dict[str, Any] | None = None, exclude_unset: bool = False
) -> tuple[dict[str, Any] | None, str | None]:
    """
    通过多阶段校验流程解析并验证 JSON 请求。

    校验流程分为四步：
    1. 校验 Content-Type 是否为 ``application/json``
    2. 校验 JSON 语法
    3. 校验负载结构是否为对象
    4. 用 Pydantic 模型校验并格式化错误信息

    参数:
        request: 包含 HTTP 请求体的 Request 对象。
        validator: 用于校验数据的 Pydantic 模型类。
        extras: 校验前额外合并进负载的字段；这些字段不会出现在最终返回结果中。
        exclude_unset: 是否排除未显式设置的字段。

    返回:
        ``(parsed_payload, error_message)``
            - 成功时返回校验后的字典与 ``None``
            - 失败时返回 ``None`` 与诊断错误消息

    说明:
        ``extras`` 仅参与校验，不会被保留到返回结果里。
    """
    if request.mimetype != "application/json":
        return None, f"Unsupported content type: Expected application/json, got {request.content_type}"
    try:
        payload = await request.get_json() or {}
    except UnsupportedMediaType:
        return None, f"Unsupported content type: Expected application/json, got {request.content_type}"
    except BadRequest:
        return None, "Malformed JSON syntax: Missing commas/brackets or invalid encoding"

    if not isinstance(payload, dict):
        return None, f"Invalid request payload: expected object, got {type(payload).__name__}"

    try:
        if extras is not None:
            payload.update(extras)
        validated_request = validator(**payload)
    except ValidationError as e:
        return None, format_validation_error_message(e)

    parsed_payload = validated_request.model_dump(by_alias=True, exclude_unset=exclude_unset)

    if extras is not None:
        for key in list(parsed_payload.keys()):
            if key in extras:
                del parsed_payload[key]

    return parsed_payload, None


def validate_and_parse_request_args(request: Request, validator: type[BaseModel], *, extras: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """
    按 Pydantic 模型校验并解析 Query 参数。

    处理流程包括：
    1. 从请求中提取 Query 参数
    2. 合并额外字段（若传入）
    3. 使用指定 Pydantic 模型校验
    4. 从结果中移除额外字段
    5. 返回解析后的数据或错误消息

    参数:
        request: 含 Query 参数的 Request 对象。
        validator: 用于校验的 Pydantic 模型类。
        extras: 仅参与校验、但不会出现在最终返回结果里的额外字段。

    返回:
        ``(parsed_args, error_message)``
            - 成功时返回校验后的参数字典与 ``None``
            - 失败时返回 ``None`` 与格式化后的错误消息
    """
    args = request.args.to_dict(flat=True)

    # 兼容 ext 参数：若它是 JSON 字符串，则先解析成 dict
    if "ext" in args and isinstance(args["ext"], str):
        import json

        try:
            args["ext"] = json.loads(args["ext"])
        except json.JSONDecodeError:
            logging.debug("Failed to decode query arg 'ext' as JSON; passing raw value to validator")

    try:
        if extras is not None:
            args.update(extras)
        validated_args = validator(**args)
    except ValidationError as e:
        return None, format_validation_error_message(e)

    parsed_args = validated_args.model_dump()
    if extras is not None:
        for key in list(parsed_args.keys()):
            if key in extras:
                del parsed_args[key]

    return parsed_args, None


def format_validation_error_message(e: ValidationError) -> str:
    """
    将校验错误整理成统一的字符串格式。

    会把 Pydantic 的 ``ValidationError`` 转成人类可读的信息，包含字段路径、
    错误描述与输入值。

    参数:
        e: 含详细错误信息的 ``ValidationError`` 实例。

    返回:
        多行字符串；每一行包含字段路径、错误消息与截断后的输入值。
    """
    error_messages = []

    for error in e.errors():
        field = ".".join(map(str, error["loc"]))
        msg = error["msg"]
        input_val = error["input"]
        input_str = str(input_val)

        if len(input_str) > 128:
            input_str = input_str[:125] + "..."

        error_msg = f"Field: <{field}> - Message: <{msg}> - Value: <{input_str}>"
        error_messages.append(error_msg)

    return "\n".join(error_messages)


def normalize_str(v: Any) -> Any:
    """
    规范化字符串值，同时保持非字符串输入不变。

    若输入为字符串，会先 ``strip()`` 再转小写；否则原样返回。
    """
    if isinstance(v, str):
        stripped = v.strip()
        normalized = stripped.lower()
        return normalized
    return v


def validate_uuid1_hex(v: Any) -> str:
    """
    校验输入是否为合法 UUID，并转成 32 位十六进制字符串。

    函数名为兼容历史保留，但当前只校验 UUID *格式*，不再强制必须是 v1，
    因为系统里有些 ID 来自外部导入，可能使用其他版本的 UUID。
    """
    try:
        if isinstance(v, UUID):
            uuid_obj = v
        elif isinstance(v, str):
            uuid_obj = UUID(v)
        else:
            raise TypeError
        return uuid_obj.hex
    except (AttributeError, ValueError, TypeError):
        raise PydanticCustomError("invalid_uuid_format", "Invalid UUID format")


class Base(BaseModel):
    """严格基类：额外未知字段一律拒绝（extra=forbid），且开启 strict 类型。"""

    model_config = ConfigDict(extra="forbid", strict=True)


class RaptorConfig(Base):
    """RAPTOR 摘要聚类相关的解析配置（是否启用、prompt、聚类参数等）。"""

    use_raptor: Annotated[bool, Field(default=False)]
    prompt: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
        Field(
            default="Please summarize the following paragraphs. Be careful with the numbers, do not make things up. Paragraphs as following:\n      {cluster_content}\nThe above is the content you need to summarize."
        ),
    ]
    max_token: Annotated[int, Field(default=256, ge=1, le=2048)]
    threshold: Annotated[float, Field(default=0.1, ge=0.0, le=1.0)]
    max_cluster: Annotated[int, Field(default=64, ge=1, le=1024)]
    random_seed: Annotated[int, Field(default=0, ge=0)]
    scope: Annotated[Literal["file", "dataset"], Field(default="file")]
    clustering_method: Annotated[Literal["gmm", "ahc"], Field(default="gmm")]
    tree_builder: Annotated[Literal["raptor", "psi"], Field(default="raptor")]
    auto_disable_for_structured_data: Annotated[bool, Field(default=True)]
    ext: Annotated[dict, Field(default={})]


class GraphragConfig(Base):
    """GraphRAG 知识图谱相关配置（实体类型、方法 light/general/ner 等）。"""

    use_graphrag: Annotated[bool, Field(default=False)]
    entity_types: Annotated[list[str], Field(default_factory=lambda: ["organization", "person", "geo", "event", "category"])]
    method: Annotated[Literal["light", "general", "ner"], Field(default="light")]
    community: Annotated[bool, Field(default=False)]
    resolution: Annotated[bool, Field(default=False)]
    batch_chunk_token_size: Annotated[int, Field(default=4096, ge=512, le=8196)]
    retry_attempts: Annotated[int, Field(default=2, ge=1, le=10)]
    retry_backoff_seconds: Annotated[float, Field(default=2.0, ge=0.0, le=600.0)]
    retry_backoff_max_seconds: Annotated[float, Field(default=60.0, ge=0.0, le=3600.0)]
    build_subgraph_timeout_per_chunk_seconds: Annotated[int, Field(default=300, ge=1, le=86400)]
    build_subgraph_min_timeout_seconds: Annotated[int, Field(default=600, ge=1, le=86400)]
    merge_timeout_seconds: Annotated[int, Field(default=180, ge=0, le=86400)]
    resolution_timeout_seconds: Annotated[int, Field(default=1800, ge=0, le=86400)]
    community_timeout_seconds: Annotated[int, Field(default=1800, ge=0, le=86400)]
    lock_acquire_timeout_seconds: Annotated[int, Field(default=600, ge=0, le=86400)]


class ParentChildConfig(Base):
    """父子分块（parent-child）配置：是否启用及子块分隔符。"""

    use_parent_child: Annotated[bool, Field(default=False)]
    children_delimiter: Annotated[str, Field(default=r"\n", min_length=1)]


class AutoMetadataField(Base):
    """自动元数据单个字段的定义：key、类型、描述、可选枚举。"""

    key: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255), Field(...)]
    type: Annotated[Literal["string", "list", "time", "number"], Field(...)]
    description: Annotated[str | None, Field(default=None, max_length=65535)]
    enum: Annotated[list[str] | None, Field(default=None)]


class AutoMetadataConfig(Base):
    """挂在数据集上的自动元数据总配置（自定义 + 内置字段列表）。"""

    metadata: Annotated[list[AutoMetadataField], Field(default_factory=list)]
    built_in_metadata: Annotated[list[AutoMetadataField], Field(default_factory=list)]


TableColumnRole = Literal["indexing", "metadata", "both"]


class ParserConfig(Base):
    """数据集解析器完整配置（分块、RAPTOR、GraphRAG、表格列角色等）。"""

    auto_keywords: Annotated[int, Field(default=0, ge=0, le=32)]
    auto_questions: Annotated[int, Field(default=0, ge=0, le=10)]
    chunk_token_num: Annotated[int, Field(default=512, ge=1, le=2048)]
    delimiter: Annotated[str, Field(default=r"\n", min_length=1)]
    graphrag: Annotated[GraphragConfig, Field(default_factory=lambda: GraphragConfig(use_graphrag=False))]
    html4excel: Annotated[bool, Field(default=False)]
    layout_recognize: Annotated[str, Field(default="DeepDOC")]
    parent_child: Annotated[ParentChildConfig, Field(default_factory=lambda: ParentChildConfig(use_parent_child=False))]
    raptor: Annotated[RaptorConfig, Field(default_factory=lambda: RaptorConfig(use_raptor=False))]
    tag_kb_ids: Annotated[list[str], Field(default_factory=list)]
    topn_tags: Annotated[int, Field(default=1, ge=1, le=10)]
    filename_embd_weight: Annotated[float | None, Field(default=0.1, ge=0.0, le=1.0)]
    task_page_size: Annotated[int | None, Field(default=None, ge=1)]
    pages: Annotated[list[list[int]] | None, Field(default=None)]
    compilation_template_group_id: Annotated[list[str], Field(default_factory=list)]
    ext: Annotated[dict, Field(default={})]
    # 表格解析器：列名 -> "indexing" | "metadata" | "both"；若未配置，则所有列默认为 "both"。
    # 表格解析器：`auto` 表示所有列都是 both（默认）；`manual` 表示使用 table_column_roles；None 也按 `auto` 处理。
    table_column_mode: Annotated[Literal["auto", "manual"] | None, Field(default=None)]
    # 表格解析器：列名 -> "indexing" | "metadata" | "both"；仅在 table_column_mode == "manual" 时生效。
    table_column_roles: Annotated[dict[str, TableColumnRole] | None, Field(default=None)]
    # 表格解析器：列名列表（后端首轮解析后写入，前端据此展示角色选择器）。
    table_column_names: Annotated[list[str] | None, Field(default=None)]

    @field_validator("table_column_roles", mode="before")
    @classmethod
    def legacy_vectorize_table_column_role(cls, v: Any) -> Any:
        """把历史角色值 ``vectorize`` 规范化为 ``indexing``（分块文本 + 全文检索）。"""
        if v is None or not isinstance(v, dict):
            return v
        out: dict[str, Any] = {}
        for key, val in v.items():
            k = key if isinstance(key, str) else str(key)
            out[k] = "indexing" if val == "vectorize" else val
        return out

    @field_validator("compilation_template_group_id", mode="before")
    @classmethod
    def normalize_compilation_template_group_ids(cls, v: Any) -> Any:
        """规范化compilation模板分组ids。"""
        if v is None:
            return []
        raw = [v] if isinstance(v, str) else v
        if not isinstance(raw, list):
            return []
        ids: list[str] = []
        seen: set[str] = set()
        for group_id in raw:
            if not isinstance(group_id, str):
                continue
            group_id = group_id.strip()
            if group_id and group_id not in seen:
                seen.add(group_id)
                ids.append(group_id)
        return ids


class UpdateDocumentReq(Base):
    """
    更新文档请求模型。

    校验名称、分块方法、启用状态等字段；extra=ignore 表示多余字段会被忽略。
    """

    model_config = ConfigDict(extra="ignore")
    name: Annotated[str | None, Field(default=None, max_length=65535)]
    chunk_method: Annotated[str | None, Field(default=None, max_length=65535)]
    pipeline_id: Annotated[str | None, Field(default=None, max_length=65535)]
    enabled: Annotated[int | None, Field(default=None, ge=0, le=1)]
    chunk_count: Annotated[int | None, Field(default=None, ge=0)]
    token_count: Annotated[int | None, Field(default=None, ge=0)]
    progress: Annotated[float | None, Field(default=None, ge=0.0, le=1.0)]
    parser_config: Annotated[ParserConfig | None, Field(default=None)]
    meta_fields: Annotated[dict | None, Field(default={})]

    @field_validator("chunk_method", mode="after")
    @classmethod
    def validate_document_chunk_method(cls, chunk_method: str | None):
        """校验可选的文档解析方法。"""
        if chunk_method:
            # 仅在传入 chunk_method 时做合法性校验
            valid_chunk_method = {"naive", "manual", "qa", "table", "paper", "book", "laws", "presentation", "picture", "one", "knowledge_graph", "email", "tag"}
            if chunk_method not in valid_chunk_method:
                raise PydanticCustomError("format_invalid", "`chunk_method` {chunk_method} doesn't exist", {"chunk_method": chunk_method})

        return chunk_method

    @field_validator("enabled", mode="after")
    @classmethod
    def validate_document_enabled(cls, enabled: str | None):
        """校验可选的启用标记。"""
        if enabled:
            converted = int(enabled)
            if converted < 0 or converted > 1:
                raise PydanticCustomError("format_invalid", "`enabled` value invalid, only accept 0 or 1 but is {enabled}", {"enabled": enabled})

        return enabled

    @field_validator("meta_fields", mode="after")
    @classmethod
    def validate_document_meta_fields(cls, meta_fields: dict | None):
        """校验用户传入的文档元数据值。"""
        if meta_fields is None:
            return None

        if not isinstance(meta_fields, dict):
            raise PydanticCustomError("format_invalid", "Only dictionary type supported")
        for k, v in meta_fields.items():
            if isinstance(v, list):
                if not all(isinstance(i, (str, int, float)) for i in v):
                    raise PydanticCustomError("format_invalid", "The type is not supported in list: {v}", {"v": v})
            elif not isinstance(v, (str, int, float)):
                raise PydanticCustomError("format_invalid", "The type is not supported: {v}", {"v": v})
        return meta_fields


class CreateDatasetReq(Base):
    """创建数据集请求：名称、权限、分块方法、parser_config、embedding 等。"""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=DATASET_NAME_LIMIT), Field(...)]
    avatar: Annotated[str | None, Field(default=None, max_length=65535)]
    description: Annotated[str | None, Field(default=None, max_length=65535)]
    embedding_model: Annotated[str | None, Field(default=None, max_length=255, serialization_alias="embd_id")]
    permission: Annotated[Literal["me", "team"], Field(default="me", min_length=1, max_length=16)]
    parse_type: Annotated[int | None, Field(default=None, ge=0, le=64)]
    pipeline_id: Annotated[str | None, Field(default=None, min_length=32, max_length=32, serialization_alias="pipeline_id")]
    chunk_method: Annotated[str | None, Field(default=None, serialization_alias="parser_id")]
    parser_config: Annotated[ParserConfig | None, Field(default=None)]
    auto_metadata_config: Annotated[AutoMetadataConfig | None, Field(default=None)]
    ext: Annotated[dict, Field(default={})]

    @field_validator("pipeline_id", mode="before")
    @classmethod
    def handle_pipeline_id(cls, v: str | None, info: ValidationInfo):
        """当 parse_type 选择直解析模式时，丢弃 pipeline_id。"""
        if v is None:
            return v
        if info.data.get("parse_type", 0) == 1:
            v = None
        return v

    @field_validator("avatar", mode="after")
    @classmethod
    def validate_avatar_base64(cls, v: str | None) -> str | None:
        """
        校验 Base64 头像字符串的结构与 MIME 类型是否合法。

        会依次检查：
        1. 是否包含 MIME 前缀
        2. 前缀格式是否合法
        3. MIME 类型是否在支持范围内
        """
        if not v:  # cover both None and empty string
            return v

        if "," in v:
            prefix, _ = v.split(",", 1)
            if not prefix.startswith("data:"):
                raise PydanticCustomError("format_invalid", "Invalid MIME prefix format. Must start with 'data:'")

            mime_type = prefix[5:].split(";")[0]
            supported_mime_types = ["image/jpeg", "image/png"]
            if mime_type not in supported_mime_types:
                raise PydanticCustomError("format_invalid", "Unsupported MIME type. Allowed: {supported_mime_types}", {"supported_mime_types": supported_mime_types})

            return v
        else:
            raise PydanticCustomError("format_invalid", "Missing MIME prefix. Expected format: data:<mime>;base64,<data>")

    @field_validator("embedding_model", mode="before")
    @classmethod
    def normalize_embedding_model(cls, v: Any) -> Any:
        """去掉 embedding 模型字符串首尾空白。"""
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("embedding_model", mode="after")
    @classmethod
    def validate_embedding_model(cls, v: str | None) -> str | None:
        """
        校验 embedding 模型标识格式。

        合法值要么是 ``<model_name>@<provider>`` 形式，要么是 32 位十六进制的
        ``tenant_model.id``。
        """
        if isinstance(v, str):
            if re.fullmatch(r"[0-9a-fA-F]{32}", v):
                return v

            if "@" not in v:
                raise PydanticCustomError("format_invalid", "Embedding model identifier must follow <model_name>@<provider> format")

            components = v.split("@", 1)
            if len(components) != 2 or not all(components):
                raise PydanticCustomError("format_invalid", "Both model_name and provider must be non-empty strings")

            model_name, provider = components
            if not model_name.strip() or not provider.strip():
                raise PydanticCustomError("format_invalid", "Model name and provider cannot be whitespace-only strings")
        return v

    # @field_validator("permission", mode="before")
    # @classmethod
    # def normalize_permission(cls, v: Any) -> Any:
    #     return normalize_str(v)

    @field_validator("parser_config", mode="before")
    @classmethod
    def normalize_empty_parser_config(cls, v: Any) -> Any:
        """
        规范化空的 parser 配置：把空字典 ``{}`` 转为 ``None``。
        """
        if v == {}:
            return None
        return v

    @field_validator("parser_config", mode="after")
    @classmethod
    def validate_parser_config_json_length(cls, v: ParserConfig | None) -> ParserConfig | None:
        """
        校验 parser_config 序列化为 JSON 后的长度限制。

        若配置为空则跳过；否则会序列化后检查长度是否超过 65535。
        """
        if v is None:
            return None

        if (json_str := v.model_dump_json()) and len(json_str) > 65535:
            raise PydanticCustomError("string_too_long", "Parser config exceeds size limit (max 65,535 characters). Current size: {actual}", {"actual": len(json_str)})
        return v

    @field_validator("pipeline_id", mode="after")
    @classmethod
    def validate_pipeline_id(cls, v: str | None) -> str | None:
        """若传入 pipeline_id，则要求它是 32 位小写十六进制字符串。"""
        if v is None:
            return None
        if v == "":
            return None
        if len(v) != 32:
            raise PydanticCustomError("format_invalid", "pipeline_id must be 32 hex characters")
        if any(ch not in string.hexdigits for ch in v):
            raise PydanticCustomError("format_invalid", "pipeline_id must be hexadecimal")
        return v.lower()

    @model_validator(mode="after")
    def validate_parser_dependency(self) -> "CreateDatasetReq":
        """
        处理 parser_id / parse_type / pipeline_id 之间的条件依赖。

        规则：
        - 若未传 parser_id：
          - parse_type 与 pipeline_id 都没传时，默认 chunk_method = ``naive``
          - 两者都传时，允许走 ingestion pipeline 模式
        - 若传了 parser_id：
          - parse_type 只能是 ``None`` 或 ``1``
          - 且不能再传 pipeline_id
        """
        # chunk_method 未显式传入时的处理逻辑
        if self.chunk_method is None and "chunk_method" not in self.model_fields_set:
            # 三者都没传时，默认用 naive
            if self.parse_type is None and self.pipeline_id is None:
                object.__setattr__(self, "chunk_method", "naive")
                return self
            # 省略 parser_id 时，parse_type 与 pipeline_id 必须成对出现
            if self.parse_type is None or self.pipeline_id is None:
                missing = []
                if self.parse_type is None:
                    missing.append("parse_type")
                if self.pipeline_id is None:
                    missing.append("pipeline_id")
                raise PydanticCustomError(
                    "dependency_error",
                    "parser_id omitted → required fields missing: {fields}",
                    {"fields": ", ".join(missing)},
                )
            # 两者都提供时，允许 pipeline 模式
            return self

        # 已传 parser_id：parse_type 只能为 None/1，且不能再有 pipeline_id
        if isinstance(self.chunk_method, str):
            invalid = []
            if self.parse_type not in [None, 1] or self.pipeline_id is not None:
                if self.parse_type not in [None, 1]:
                    invalid.append("parse_type")
                if self.pipeline_id is not None:
                    invalid.append("pipeline_id")
                raise PydanticCustomError(
                    "dependency_error",
                    "parser_id provided → disallowed fields present: {fields}",
                    {"fields": ", ".join(invalid)},
                )
        return self

    @field_validator("chunk_method", mode="wrap")
    @classmethod
    def validate_chunk_method(cls, v: Any, handler, info: ValidationInfo) -> Any:
        """包装 chunk_method 校验，统一报错文案，也覆盖类型错误（如 list）。"""
        allowed = {"naive", "book", "email", "laws", "manual", "one", "paper", "picture", "presentation", "qa", "table", "tag", "resume"}
        error_msg = "Input should be 'naive', 'book', 'email', 'laws', 'manual', 'one', 'paper', 'picture', 'presentation', 'qa', 'table', 'tag' or 'resume'"
        try:
            # 先运行内部校验（含类型检查）
            result = handler(v)
        except Exception:
            raise PydanticCustomError("literal_error", error_msg)
            # 字段缺省时 handler 不一定触发；这里把 None 视为显式非法值
        if not result and not info.data.get("pipeline_id", None):
            raise PydanticCustomError("literal_error", error_msg)
        # handler 通过后，再补做枚举值校验
        if result and result not in allowed:
            raise PydanticCustomError("literal_error", error_msg)
        return result


class UpdateDatasetReq(CreateDatasetReq):
    """更新数据集请求：在创建模型基础上强制带 dataset_id，并放宽部分默认值。"""

    dataset_id: Annotated[str, Field(...)]
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=DATASET_NAME_LIMIT), Field(default="")]
    pagerank: Annotated[int, Field(default=0, ge=0, le=100)]
    language: Annotated[str | None, Field(default=None, max_length=32)]
    connectors: Annotated[list[dict[str, Any]], Field(default_factory=list)]

    @field_validator("dataset_id", mode="before")
    @classmethod
    def validate_dataset_id(cls, v: Any) -> str:
        """校验并规范化 dataset_id。"""
        return validate_uuid1_hex(v)


class DeleteReq(Base):
    """批量删除请求基类：ids 列表或 delete_all 开关。"""

    ids: Annotated[list[str] | None, Field(default=None)]
    delete_all: Annotated[bool, Field(default=False)]

    @field_validator("ids", mode="after")
    @classmethod
    def validate_ids(cls, v_list: list[str] | None) -> list[str] | None:
        """
        校验并规范化 UUID 列表，同时兼容 ``None``。

        会逐项校验 UUID 格式、转成 32 位十六进制字符串，并拒绝重复 ID。
        """
        if v_list is None:
            return None

        ids_list = []
        for v in v_list:
            try:
                ids_list.append(validate_uuid1_hex(v))
            except PydanticCustomError as e:
                raise e

        duplicates = [item for item, count in Counter(ids_list).items() if count > 1]
        if duplicates:
            duplicates_str = ", ".join(duplicates)
            raise PydanticCustomError("duplicate_uuids", "Duplicate ids: '{duplicate_ids}'", {"duplicate_ids": duplicates_str})

        return ids_list


class DeleteDatasetReq(DeleteReq):
    """删除数据集请求（继承 DeleteReq）。"""

    ...


class DeleteDocumentReq(DeleteReq):
    """删除文档请求；ids 不强制 UUID1（连接器文档可能用非 UUID）。"""

    @field_validator("ids", mode="after")
    @classmethod
    def validate_ids(cls, v_list: list[str] | None) -> list[str] | None:
        """
        校验文档 ID 列表，但不强制要求 UUID 格式。

        连接器导入的文档可能使用非 UUID 标识，因此这里只检查唯一性，
        是否真实存在交给删除 API 再判断。
        """
        if v_list is None:
            return None

        duplicates = [item for item, count in Counter(v_list).items() if count > 1]
        if duplicates:
            duplicates_str = ", ".join(duplicates)
            raise PydanticCustomError(
                "duplicate_uuids",
                "Duplicate ids: '{duplicate_ids}'",
                {"duplicate_ids": duplicates_str},
            )

        return v_list


class SearchDatasetReq(BaseModel):
    """单数据集检索请求：问题、分页、相似度阈值、是否用知识图谱等。"""

    model_config = ConfigDict(extra="ignore")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(...)]
    doc_ids: Annotated[list[str], Field(default=[])]
    page: Annotated[int, Field(default=1, ge=1)]
    size: Annotated[int, Field(default=30, ge=1)]
    top_k: Annotated[int, Field(default=1024, ge=1)]
    similarity_threshold: Annotated[float, Field(default=0.0, ge=0.0, le=1.0)]
    vector_similarity_weight: Annotated[float, Field(default=0.3, ge=0.0, le=1.0)]
    use_kg: Annotated[bool, Field(default=False)]
    cross_languages: Annotated[list[str], Field(default=[])]
    keyword: Annotated[bool, Field(default=False)]
    search_id: Annotated[str | None, Field(default=None)]
    rerank_id: Annotated[str | None, Field(default=None)]
    tenant_rerank_id: Annotated[str | None, Field(default=None)]
    meta_data_filter: Annotated[dict | None, Field(default=None)]


class SearchDatasetsReq(BaseModel):
    """跨多个数据集检索请求：必填 dataset_ids + 检索参数。"""

    model_config = ConfigDict(extra="ignore")

    dataset_ids: Annotated[list[str], Field(..., min_length=1)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(...)]
    doc_ids: Annotated[list[str], Field(default=[])]
    page: Annotated[int, Field(default=1, ge=1)]
    size: Annotated[int, Field(default=30, ge=1)]
    top_k: Annotated[int, Field(default=1024, ge=1)]
    similarity_threshold: Annotated[float, Field(default=0.0, ge=0.0, le=1.0)]
    vector_similarity_weight: Annotated[float, Field(default=0.3, ge=0.0, le=1.0)]
    use_kg: Annotated[bool, Field(default=False)]
    cross_languages: Annotated[list[str], Field(default=[])]
    keyword: Annotated[bool, Field(default=False)]
    search_id: Annotated[str | None, Field(default=None)]
    rerank_id: Annotated[str | None, Field(default=None)]
    tenant_rerank_id: Annotated[str | None, Field(default=None)]
    meta_data_filter: Annotated[dict | None, Field(default=None)]


class BaseListReq(BaseModel):
    """列表类接口共用的分页/排序字段。"""

    model_config = ConfigDict(extra="forbid")

    id: Annotated[str | None, Field(default=None)]
    name: Annotated[str | None, Field(default=None)]
    page: Annotated[int, Field(default=1, ge=1)]
    page_size: Annotated[int, Field(default=30, ge=1)]
    orderby: Annotated[Literal["create_time", "update_time"], Field(default="create_time")]
    desc: Annotated[bool, Field(default=True)]

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, v: Any) -> str:
        """校验并规范化列表过滤条件里的可选 id。"""
        return validate_uuid1_hex(v)

    @field_validator("page_size")
    @classmethod
    def validate_page_size(cls, v: int) -> int:

        """校验页面size。"""
        return validate_rest_api_page_size(v)


class ListDatasetReq(BaseListReq):
    """列出数据集请求（可附带解析状态）。"""

    include_parsing_status: Annotated[bool, Field(default=False)]
    ext: Annotated[dict, Field(default={})]


# ---- 文件管理请求模型 ----
# 文件管理相关请求体


class CreateFolderReq(Base):
    """创建文件夹请求。"""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255), Field(...)]
    parent_id: Annotated[str | None, Field(default=None)]
    type: Annotated[str | None, Field(default=None)]


class DeleteFileReq(Base):
    """删除文件请求（至少一个 id）。"""

    ids: Annotated[list[str], Field(min_length=1)]


class MoveFileReq(Base):
    """移动或重命名文件：至少提供目标目录或新文件名之一。"""

    src_file_ids: Annotated[list[str], Field(min_length=1)]
    dest_file_id: Annotated[str | None, Field(default=None)]
    new_name: Annotated[str | None, StringConstraints(strip_whitespace=True, min_length=1, max_length=255), Field(default=None)]

    @model_validator(mode="after")
    def check_operation(self):
        """必须提供 dest_file_id 或 new_name；重命名时 src 只能有一个文件。"""
        if not self.dest_file_id and not self.new_name:
            raise ValueError("At least one of dest_file_id or new_name must be provided")
        if self.new_name and len(self.src_file_ids) > 1:
            raise ValueError("new_name can only be used with a single file")
        return self


class ListFileReq(BaseModel):
    """列出文件请求：父目录、关键字、分页排序。"""

    model_config = ConfigDict(extra="forbid")

    parent_id: Annotated[str | None, Field(default=None)]
    keywords: Annotated[str, Field(default="")]
    page: Annotated[int, Field(default=1, ge=1)]
    page_size: Annotated[int, Field(default=15, ge=1)]
    orderby: Annotated[str, Field(default="create_time")]
    desc: Annotated[bool, Field(default=True)]

    @field_validator("page_size")
    @classmethod
    def validate_page_size(cls, v: int) -> int:

        """校验页面size。"""
        return validate_rest_api_page_size(v)


def validate_immutable_fields(update_doc_req: UpdateDocumentReq, doc):
    """
    校验更新请求是否试图改动不可变字段（chunk_count / token_count / progress）。

    这些字段不能被用户直接修改；若请求值与数据库值不一致，就返回错误。
    """
    if update_doc_req.chunk_count is not None and update_doc_req.chunk_count != int(getattr(doc, "chunk_num", -1)):
        return "Can't change `chunk_count`.", RetCode.DATA_ERROR

    if update_doc_req.token_count is not None and update_doc_req.token_count != int(getattr(doc, "token_num", -1)):
        return "Can't change `token_count`.", RetCode.DATA_ERROR

    if update_doc_req.progress is not None:
        progress_from_db = float(getattr(doc, "progress", -1.0))
        # 浮点数比较不应直接使用 ==
        if not math.isclose(update_doc_req.progress, progress_from_db):
            return "Can't change `progress`.", RetCode.DATA_ERROR

    return None, None


def validate_document_name(req_doc_name: str, doc, docs_from_name):
    """
    校验文档重命名是否合法。

    规则包括：
    - 必须是字符串
    - 不得超过文件名长度限制
    - 不允许修改扩展名
    - 同一数据集内不能与现有文档重名
    """
    if not isinstance(req_doc_name, str):
        return f"AttributeError('{type(req_doc_name).__name__}' object has no attribute 'encode')", RetCode.EXCEPTION_ERROR
    if len(req_doc_name.encode("utf-8")) > FILE_NAME_LEN_LIMIT:
        return f"File name must be {FILE_NAME_LEN_LIMIT} bytes or less.", RetCode.ARGUMENT_ERROR
    if pathlib.Path(req_doc_name.lower()).suffix != pathlib.Path(doc.name.lower()).suffix:
        return "The extension of file can't be changed", RetCode.ARGUMENT_ERROR

    for d in docs_from_name:
        if d.name == req_doc_name:
            return "Duplicated document name in the same dataset.", RetCode.DATA_ERROR
    return None, None


def validate_chunk_method(doc, chunk_method=None):
    """
    校验文档的 chunk_method 更新是否合法。

    主要用于拦截空字符串，以及当前尚不支持的可视化文档类型。
    """
    if chunk_method is not None and len(chunk_method) == 0:  # will not be detected in UpdateDocumentReq
        return "`chunk_method` (empty string) is not valid", RetCode.DATA_ERROR
    if doc.type == FileType.VISUAL or re.search(r"\.(ppt|pptx|pages)$", doc.name):
        return "Not supported yet!", RetCode.DATA_ERROR
    return None, None
