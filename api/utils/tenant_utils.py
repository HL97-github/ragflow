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
租户模型 ID 补全（llm_id → tenant_llm_id）
================================================================================

【这个文件是干什么的？】
  请求参数里往往只有「模型名字」字段（如 llm_id、embd_id），但下游执行需要
  「租户绑定模型记录」的主键 tenant_xxx_id。
  本函数按租户去 TenantLLMService 查库，把查到的 id 写回 param_dict。

【在项目中的角色】
  - 对话、Agent、Memory 等创建/更新接口在落库前调用，统一补齐租户模型关联。

【几个初学者需要知道的概念】
  - 多模型类型：CHAT / EMBEDDING / SPEECH2TEXT / IMAGE2TEXT / RERANK / TTS。
  - strict=True：查不到就抛 ArgumentException；False：写 0 表示未绑定。
  - CHAT 会多试一次不带 model_type 的查询（兼容历史数据）。

【谁调用它？】
  - 各类需要绑定租户 LLM 配置的 API/Service。
================================================================================
"""
from common.constants import LLMType
from common.exceptions import ArgumentException
from api.db.services.tenant_llm_service import TenantLLMService

# 请求字段名 → 模型类型枚举
_KEY_TO_MODEL_TYPE = {
    "llm_id": LLMType.CHAT,
    "embd_id": LLMType.EMBEDDING,
    "asr_id": LLMType.SPEECH2TEXT,
    "img2txt_id": LLMType.IMAGE2TEXT,
    "rerank_id": LLMType.RERANK,
    "tts_id": LLMType.TTS,
}


def ensure_tenant_model_id_for_params(tenant_id: str, param_dict: dict, *, strict: bool = False) -> dict:
    """
    若 param 里有 llm_id 等且尚无 tenant_llm_id 等字段，则查库补齐。

    参数:
        tenant_id: 租户 ID。
        param_dict: 会被原地 update 的参数字典。
        strict: 找不到模型时是否抛错。
    返回:
        同一个 param_dict（已补字段）。
    """
    for key in ["llm_id", "embd_id", "asr_id", "img2txt_id", "rerank_id", "tts_id"]:
        # 有模型名、但还没有 tenant_ 前缀字段时才处理
        if param_dict.get(key) and not param_dict.get(f"tenant_{key}"):
            model_type = _KEY_TO_MODEL_TYPE.get(key)
            tenant_model = TenantLLMService.get_api_key(tenant_id, param_dict[key], model_type)
            # 聊天模型额外兼容：历史记录可能没填 model_type
            if not tenant_model and model_type == LLMType.CHAT:
                tenant_model = TenantLLMService.get_api_key(tenant_id, param_dict[key])
            if tenant_model:
                param_dict.update({f"tenant_{key}": tenant_model.id})
            else:
                if strict:
                    model_type_val = model_type.value if hasattr(model_type, "value") else model_type
                    raise ArgumentException(
                        f"Tenant Model with name {param_dict[key]} and type {model_type_val} not found"
                    )
                # 非严格模式：用 0 占位表示未找到绑定
                param_dict.update({f"tenant_{key}": 0})
    return param_dict
