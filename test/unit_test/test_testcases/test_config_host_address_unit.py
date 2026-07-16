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
模块概述：
本模块收集 `test/unit_test/test_testcases/test_config_host_address_unit.py` 的单元测试，围绕 `config host address unit` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.p2


CONFIG_ENV_KEYS = {
    "API_PROXY_SCHEME",
    "GO_HTTP_PORT",
    "HOST_ADDRESS",
    "SVR_HTTP_PORT",
}


def _host_address(**env_overrides: str) -> str:
    """执行 `host address` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": ".",
            "ZHIPU_AI_API_KEY": "dummy",
            "SILICONFLOW_API_KEY": "dummy",
        }
    )
    for key in CONFIG_ENV_KEYS:
        env.pop(key, None)
    env.update(env_overrides)
    return subprocess.check_output(
        [sys.executable, "-c", "from test.testcases.configs import HOST_ADDRESS; print(HOST_ADDRESS)"],
        env=env,
        text=True,
    ).strip()


def test_explicit_host_address_wins():
    """验证 `测试 explicit host address wins` 场景的行为与断言结果保持一致。"""
    assert _host_address(HOST_ADDRESS="http://example.test:1234", API_PROXY_SCHEME="go") == "http://example.test:1234"


def test_default_host_address_only_changes_for_go_proxy_scheme():
    """验证 `测试 默认 host address 仅 changes 用于 go proxy scheme` 场景的行为与断言结果保持一致。"""
    assert _host_address(API_PROXY_SCHEME="python") == "http://127.0.0.1:9380"
    assert _host_address(API_PROXY_SCHEME="python", SVR_HTTP_PORT="19380") == "http://127.0.0.1:9380"
    assert _host_address(API_PROXY_SCHEME="go") == "http://127.0.0.1:9384"
    assert _host_address(API_PROXY_SCHEME="go", GO_HTTP_PORT="19384") == "http://127.0.0.1:19384"


def test_default_host_address_uses_docker_go_port(monkeypatch, tmp_path):
    """验证 `测试 默认 host address 使用 docker go port` 场景的行为与断言结果保持一致。"""
    from test.testcases import configs

    docker_env = tmp_path / "docker.env"
    docker_env.write_text("GO_HTTP_PORT=19384\n")
    monkeypatch.setattr(configs, "_DOCKER_ENV", Path(docker_env))
    monkeypatch.setattr(configs, "API_PROXY_SCHEME", "go")
    for key in CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    assert configs._default_host_address() == "http://127.0.0.1:19384"


def test_non_json_setup_response_is_only_tolerated_in_go_mode(monkeypatch):
    """验证 `测试 non json setup 响应 是 仅 tolerated 在 go mode` 场景的行为与断言结果保持一致。"""
    from test.testcases import conftest

    response = SimpleNamespace(
        json=lambda: (_ for _ in ()).throw(ValueError("not json")),
        text="Internal Server Error",
        reason="Internal Server Error",
        status_code=500,
    )

    monkeypatch.setattr(conftest, "API_PROXY_SCHEME", "go")
    assert conftest._response_json_or_warning(response, "setup") == {
        "code": 500,
        "message": "setup returned non-JSON response: Internal Server Error",
    }

    monkeypatch.setattr(conftest, "API_PROXY_SCHEME", "python")
    with pytest.raises(ValueError, match="not json"):
        conftest._response_json_or_warning(response, "setup")
