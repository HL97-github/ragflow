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
跨表联合业务包（api/db/joint_services/）
================================================================================

【这个文件是干什么的？】
  本包存放「一次流程要写多张表 / 调多个 Service」的编排代码。
  与 services/ 里「单表为主的 CRUD」相对：joint_services 更偏业务流程。

【在 RAGFlow 中的位置】
  api/db/joint_services/ 位于 services 之上一层，被 api/apps 或其它模块直接调用。

【主要被谁调用？】
  - user_account_service：注册/删号
  - tenant_model_service：解析租户模型配置
  - memory_message_service：记忆写入与向量化

【阅读建议】
  按业务场景打开对应模块：先看函数 docstring，再跟调用链进 services。
================================================================================
"""
