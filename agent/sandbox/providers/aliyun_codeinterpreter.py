#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
阿里云 Code Interpreter provider（对接官方 agentrun-sdk）
================================================================================

【这个文件是干什么的？】
  提供阿里云 Function Compute Code Interpreter 的 provider 适配层，负责读取配置、
  建立 SDK 客户端、创建沙箱、执行代码并解析返回结果。

【在项目中的角色】
  - 它是一个云端执行后端实现，让 RAGFlow 可以把 Agent 生成的代码交给阿里云沙箱执行。
  - 它和本地、SSH、自托管 provider 共享同一套上层接口，但底层调用的是官方 SDK。

【几个初学者需要知道的概念】
  - provider 是执行后端适配器；这里适配的是阿里云的 Code Interpreter 服务。
  - `agentrun-sdk` 是官方 Python SDK，屏蔽了底层 API 调用细节。
  - 该服务的执行超时有硬上限，因此这里会主动把 timeout 收敛到允许范围内。

【谁调用它？】
  - `agent/sandbox/client.py`
  - 阿里云 provider 的单元测试与集成测试
================================================================================
"""

import logging
import os
import time
import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from agentrun.sandbox import TemplateType, CodeLanguage, Template, TemplateInput, Sandbox
from agentrun.utils.config import Config
from agentrun.utils.exception import ServerError

from agent.sandbox.result_protocol import build_javascript_wrapper, build_python_wrapper, extract_structured_result
from .base import SandboxProvider, SandboxInstance, ExecutionResult

logger = logging.getLogger(__name__)


class AliyunCodeInterpreterProvider(SandboxProvider):
    """
    阿里云 Code Interpreter provider 的具体实现。

    它通过官方 `agentrun-sdk` 与阿里云 Function Compute 的 Code Interpreter 服务交互。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.access_key_id: Optional[str] = ""
        self.access_key_secret: Optional[str] = ""
        self.account_id: Optional[str] = ""
        self.region: str = "cn-hangzhou"
        self.template_name: str = ""
        self.timeout: int = 30
        self._initialized: bool = False
        self._config: Optional[Config] = None

    def initialize(self, config: Dict[str, Any]) -> bool:
        """
        使用阿里云凭证初始化 provider。

        Args:
            config: 配置字典，常见字段包括：
                - `access_key_id`: 阿里云 AccessKey ID
                - `access_key_secret`: 阿里云 AccessKey Secret
                - `account_id`: 阿里云主账号 ID
                - `region`: 地域（默认 `cn-hangzhou`）
                - `template_name`: 可选模板名
                - `timeout`: 请求超时时间，默认 30，最大 30

        Returns:
            初始化成功返回 True，否则返回 False
        """
        # 配置既可以来自系统设置，也可以回退到环境变量。
        access_key_id = config.get("access_key_id") or os.getenv("AGENTRUN_ACCESS_KEY_ID")
        access_key_secret = config.get("access_key_secret") or os.getenv("AGENTRUN_ACCESS_KEY_SECRET")
        account_id = config.get("account_id") or os.getenv("AGENTRUN_ACCOUNT_ID")
        region = config.get("region") or os.getenv("AGENTRUN_REGION", "cn-hangzhou")

        self.access_key_id = access_key_id
        self.access_key_secret = access_key_secret
        self.account_id = account_id
        self.region = region
        self.template_name = config.get("template_name", "")
        self.timeout = min(config.get("timeout", 30), 30)  # 服务端硬限制最多 30 秒

        logger.info(f"Aliyun Code Interpreter: Initializing with account_id={self.account_id}, region={self.region}")

        # 先校验最关键的凭证与账号字段。
        if not self.access_key_id or not self.access_key_secret:
            logger.error("Aliyun Code Interpreter: Missing access_key_id or access_key_secret")
            return False

        if not self.account_id:
            logger.error("Aliyun Code Interpreter: Missing account_id (primary account ID)")
            return False

        # 构造官方 SDK 的配置对象。
        try:
            logger.info(f"Aliyun Code Interpreter: Creating Config object with account_id={self.account_id}")
            self._config = Config(
                access_key_id=self.access_key_id,
                access_key_secret=self.access_key_secret,
                account_id=self.account_id,
                region_id=self.region,
                timeout=self.timeout,
            )
            logger.info("Aliyun Code Interpreter: Config object created successfully")

            # 初始化后立刻做一次健康检查，避免把不可用 provider 设为 active。
            if not self.health_check():
                logger.error(f"Aliyun Code Interpreter: Health check failed for region {self.region}")
                return False

            self._initialized = True
            logger.info(f"Aliyun Code Interpreter: Initialized successfully for region {self.region}")
            return True

        except Exception as e:
            logger.error(f"Aliyun Code Interpreter: Initialization failed - {str(e)}")
            return False

    def create_instance(self, template: str = "python") -> SandboxInstance:
        """
        在阿里云 Code Interpreter 中创建新实例。

        Args:
            template: 语言类型（如 `python`、`javascript`）

        Returns:
            代表该实例的 `SandboxInstance`

        Raises:
            RuntimeError: 创建失败时抛出
        """
        if not self._initialized or not self._config:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # 统一语言标识，避免上层传入别名。
        language = self._normalize_language(template)

        try:
            # 先拿到可用模板；如果没配置自定义模板，就尝试获取或创建默认模板。
            if self.template_name:
                # 直接使用管理员显式指定的模板。
                template_name = self.template_name
            else:
                # 没配模板时，按语言使用约定的默认模板名。
                default_template_name = f"ragflow-{language}-default"
                try:
                    # 先查模板是否已经存在。
                    Template.get_by_name(default_template_name, config=self._config)
                    template_name = default_template_name
                except Exception:
                    # 不存在就按默认参数创建一个。
                    template_input = TemplateInput(
                        template_name=default_template_name,
                        template_type=TemplateType.CODE_INTERPRETER,
                    )
                    Template.create(template_input, config=self._config)
                    template_name = default_template_name

            # 基于模板直接创建一个云端 sandbox。
            sandbox = Sandbox.create(
                template_type=TemplateType.CODE_INTERPRETER,
                template_name=template_name,
                sandbox_idle_timeout_seconds=self.timeout,
                config=self._config,
            )

            instance_id = sandbox.sandbox_id

            return SandboxInstance(
                instance_id=instance_id,
                provider="aliyun_codeinterpreter",
                status="READY",
                metadata={
                    "language": language,
                    "region": self.region,
                    "account_id": self.account_id,
                    "template_name": template_name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )

        except ServerError as e:
            raise RuntimeError(f"Failed to create sandbox instance: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error creating instance: {str(e)}")

    def execute_code(self, instance_id: str, code: str, language: str, timeout: int = 10, arguments: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        在阿里云 Code Interpreter 实例中执行代码。

        Args:
            instance_id: Sandbox 实例 ID
            code: 要执行的源码
            language: 编程语言（如 python、javascript）
            timeout: 最大执行秒数（上限 30）
            arguments: 传给 `main()` 的可选参数字典

        Returns:
            包含 stdout、stderr、exit_code、metadata 的 `ExecutionResult`

        Raises:
            RuntimeError: 执行失败时抛出
            TimeoutError: 执行超时时抛出
        """
        if not self._initialized or not self._config:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # 统一语言标识，避免上层传入别名。
        normalized_lang = self._normalize_language(language)

        # 服务端有 30 秒硬上限，这里先在客户端收敛。
        timeout = min(timeout or self.timeout, 30)

        try:
            # 连接到已经创建好的 sandbox 实例。
            sandbox = Sandbox.connect(sandbox_id=instance_id, config=self._config)

            # 某些 SDK 版本里 `CodeLanguage` 只暴露了 PYTHON，因此 JavaScript 先走字符串兜底。
            code_language = CodeLanguage.PYTHON if normalized_lang == "python" else "javascript"

            # 给用户代码包一层 wrapper，统一按 `main()` 协议执行并输出结构化结果。
            args_json = json.dumps(arguments or {})
            wrapped_code = build_python_wrapper(code, args_json) if normalized_lang == "python" else build_javascript_wrapper(code, args_json)
            logger.debug(f"Aliyun Code Interpreter: Wrapped code (first 200 chars): {wrapped_code[:200]}")

            start_time = time.time()

            # 通过 SDK 的执行入口发起真正的代码执行。
            logger.info(f"Aliyun Code Interpreter: Executing code (language={normalized_lang}, timeout={timeout})")
            logger.debug(f"Aliyun Code Interpreter: Original code (first 200 chars): {code[:200]}")
            result = sandbox.context.execute(
                code=wrapped_code,
                language=code_language,
                timeout=timeout,
            )

            execution_time = time.time() - start_time
            logger.info(f"Aliyun Code Interpreter: Execution completed in {execution_time:.2f}s")
            logger.debug(f"Aliyun Code Interpreter: Raw SDK result: {result}")

            # 解析 SDK 返回的结果列表。
            results = result.get("results", []) if isinstance(result, dict) else []
            logger.info(f"Aliyun Code Interpreter: Parsed {len(results)} result items")

            # 从结果项里拆出 stdout、stderr 和最终状态。
            stdout_parts = []
            stderr_parts = []
            exit_code = 0
            execution_status = "ok"

            for item in results:
                result_type = item.get("type", "")
                text = item.get("text", "")

                if result_type == "stdout":
                    stdout_parts.append(text)
                elif result_type == "stderr":
                    stderr_parts.append(text)
                    exit_code = 1  # 只要有 stderr / error，就按失败处理。
                elif result_type == "endOfExecution":
                    execution_status = item.get("status", "ok")
                    if execution_status != "ok":
                        exit_code = 1
                elif result_type == "error":
                    stderr_parts.append(text)
                    exit_code = 1

            stdout = "\n".join(stdout_parts)
            stderr = "\n".join(stderr_parts)
            stdout, structured_result = extract_structured_result(stdout)

            logger.info(f"Aliyun Code Interpreter: stdout length={len(stdout)}, stderr length={len(stderr)}, exit_code={exit_code}")
            if stdout:
                logger.debug(f"Aliyun Code Interpreter: stdout (first 200 chars): {stdout[:200]}")
            if stderr:
                logger.debug(f"Aliyun Code Interpreter: stderr (first 200 chars): {stderr[:200]}")

            return ExecutionResult(
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                execution_time=execution_time,
                metadata={
                    "instance_id": instance_id,
                    "language": normalized_lang,
                    "context_id": result.get("contextId") if isinstance(result, dict) else None,
                    "timeout": timeout,
                    "result_present": structured_result.get("present", False),
                    "result_value": structured_result.get("value"),
                    "result_type": structured_result.get("type"),
                },
            )

        except ServerError as e:
            if "timeout" in str(e).lower():
                raise TimeoutError(f"Execution timed out after {timeout} seconds")
            raise RuntimeError(f"Failed to execute code: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during execution: {str(e)}")

    def destroy_instance(self, instance_id: str) -> bool:
        """
        销毁一个阿里云 Code Interpreter 实例。

        Args:
            instance_id: 要销毁的实例 ID

        Returns:
            销毁成功返回 True，否则返回 False
        """
        if not self._initialized or not self._config:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        try:
            # 直接按 sandbox_id 删除远端实例。
            Sandbox.delete_by_id(sandbox_id=instance_id)

            logger.info(f"Successfully destroyed sandbox instance {instance_id}")
            return True

        except ServerError as e:
            logger.error(f"Failed to destroy instance {instance_id}: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error destroying instance {instance_id}: {str(e)}")
            return False

    def health_check(self) -> bool:
        """
        检查阿里云 Code Interpreter 服务是否可访问。

        Returns:
            provider 健康时返回 True，否则返回 False
        """
        if not self._initialized and not (self.access_key_id and self.account_id):
            return False

        try:
            # 通过列模板来验证 SDK 连通性与权限是否基本可用。
            from agentrun.sandbox import Template

            templates = Template.list_templates(config=self._config)
            return templates is not None

        except Exception as e:
            logger.warning(f"Aliyun Code Interpreter health check failed: {str(e)}")
            # 只要不是明显的连接问题，通常说明服务本身至少可达。
            return "connection" not in str(e).lower()

    def get_supported_languages(self) -> List[str]:
        """
        返回当前支持的语言列表。

        Returns:
            语言标识列表
        """
        return ["python", "javascript"]

    @staticmethod
    def get_config_schema() -> Dict[str, Dict]:
        """
        返回阿里云 provider 的配置 schema。

        Returns:
            字段 schema 字典
        """
        return {
            "access_key_id": {
                "type": "string",
                "required": True,
                "label": "Access Key ID",
                "placeholder": "LTAI5t...",
                "description": "Aliyun AccessKey ID for authentication",
                "secret": False,
            },
            "access_key_secret": {
                "type": "string",
                "required": True,
                "label": "Access Key Secret",
                "placeholder": "••••••••••••••••",
                "description": "Aliyun AccessKey Secret for authentication",
                "secret": True,
            },
            "account_id": {
                "type": "string",
                "required": True,
                "label": "Account ID",
                "placeholder": "1234567890...",
                "description": "Aliyun primary account ID, required for API calls",
            },
            "region": {
                "type": "string",
                "required": False,
                "label": "Region",
                "default": "cn-hangzhou",
                "description": "Aliyun region for Code Interpreter service",
                "options": ["cn-hangzhou", "cn-beijing", "cn-shanghai", "cn-shenzhen", "cn-guangzhou"],
            },
            "template_name": {
                "type": "string",
                "required": False,
                "label": "Template Name",
                "placeholder": "my-interpreter",
                "description": "Optional sandbox template name for pre-configured environments",
            },
            "timeout": {
                "type": "integer",
                "required": False,
                "label": "Execution Timeout (seconds)",
                "default": 30,
                "min": 1,
                "max": 30,
                "description": "Code execution timeout (max 30 seconds - hard limit)",
            },
        }

    def validate_config(self, config: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        校验阿里云 provider 的配置。

        Args:
            config: 要校验的配置字典

        Returns:
            `(is_valid, error_message)` 二元组
        """
        # 校验 AccessKey ID 基本格式。
        access_key_id = config.get("access_key_id", "")
        if access_key_id and not access_key_id.startswith("LTAI"):
            return False, "Invalid AccessKey ID format (should start with 'LTAI')"

        # Account ID 是阿里云接口调用所必需的。
        account_id = config.get("account_id", "")
        if not account_id:
            return False, "Account ID is required"

        # 只允许当前显式支持的地域。
        valid_regions = ["cn-hangzhou", "cn-beijing", "cn-shanghai", "cn-shenzhen", "cn-guangzhou"]
        region = config.get("region", "cn-hangzhou")
        if region and region not in valid_regions:
            return False, f"Invalid region. Must be one of: {', '.join(valid_regions)}"

        # 服务端最多允许 30 秒。
        timeout = config.get("timeout", 30)
        if isinstance(timeout, int) and (timeout < 1 or timeout > 30):
            return False, "Timeout must be between 1 and 30 seconds"

        return True, None

    def _normalize_language(self, language: str) -> str:
        """
        把语言标识归一化成阿里云侧使用的格式。

        Args:
            language: 语言标识（如 python、python3、javascript、nodejs）

        Returns:
            归一化后的语言标识
        """
        if not language:
            return "python"

        lang_lower = language.lower()
        if lang_lower in ("python", "python3"):
            return "python"
        elif lang_lower in ("javascript", "nodejs"):
            return "javascript"
        else:
            return language
