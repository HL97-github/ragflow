"""
模块概述：
本模块收集 `test/unit_test/agent/sandbox/test_ssh_provider.py` 的单元测试，围绕 `ssh 提供方` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import base64
from types import SimpleNamespace

import pytest

from agent.sandbox.providers.ssh import SSHProvider
from agent.sandbox.result_protocol import RESULT_MARKER_PREFIX

pytestmark = pytest.mark.p3


class _FakeWritableFile:
    """提供 `FakeWritableFile` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, sftp, path: str):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._sftp = sftp
        self._path = path
        self._chunks: list[str] = []

    def write(self, content: str):
        """执行 `write` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self._chunks.append(content)

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    def __exit__(self, exc_type, exc, tb):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._sftp.files[self._path] = "".join(self._chunks).encode("utf-8")
        return False


class _FakeReadableFile:
    """提供 `FakeReadableFile` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, payload: bytes):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._payload = payload

    def read(self):
        """执行 `read` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._payload

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    def __exit__(self, exc_type, exc, tb):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return False


class _FakeSFTP:
    """提供 `FakeSFTP` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.files: dict[str, bytes] = {}
        self.closed = False

    def file(self, path: str, mode: str):
        """执行 `文件` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if "w" in mode:
            return _FakeWritableFile(self, path)
        return _FakeReadableFile(self.files[path])

    def listdir_attr(self, path: str):
        """执行 `listdir attr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        prefix = path.rstrip("/") + "/"
        names = []
        for file_path, payload in self.files.items():
            if not file_path.startswith(prefix):
                continue
            relative = file_path[len(prefix) :]
            if "/" in relative:
                continue
            names.append(
                SimpleNamespace(
                    filename=relative,
                    st_mode=0o100644,
                    st_size=len(payload),
                )
            )
        return names

    def close(self):
        """执行 `关闭` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.closed = True


class _FakeClient:
    """提供 `FakeClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, sftp: _FakeSFTP):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._sftp = sftp
        self.closed = False

    def open_sftp(self):
        """执行 `open sftp` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._sftp

    def close(self):
        """执行 `关闭` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.closed = True


def _build_provider():
    """执行 `构造 提供方` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    provider = SSHProvider()
    provider.host = "example.com"
    provider.port = 22
    provider.username = "ragflow"
    provider.password = "secret"
    provider.work_dir = "/tmp"
    provider.command_template = "cd {workspace} && python3 {script_path}"
    provider.timeout = 5
    provider.max_output_bytes = 1024 * 1024
    provider.max_artifacts = 20
    provider.max_artifact_bytes = 1024 * 1024
    provider._initialized = True
    return provider


def test_ssh_provider_executes_python_main_and_collects_artifacts(monkeypatch):
    """验证 `测试 ssh 提供方 executes python main 并且 collects artifacts` 场景的行为与断言结果保持一致。"""
    provider = _build_provider()
    fake_sftp = _FakeSFTP()
    fake_client = _FakeClient(fake_sftp)
    executed_commands: list[str] = []

    monkeypatch.setattr(provider, "_create_ssh_client", lambda: fake_client)
    monkeypatch.setattr(provider, "_create_remote_workspace", lambda client: "/tmp/ws-123")

    def _run_remote_command(client, command: str, timeout: int):
        """执行 `运行 remote command` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        executed_commands.append(command)
        if command.startswith("mkdir -p "):
            return "", "", 0
        if command.startswith("cd /tmp/ws-123 && python3 /tmp/ws-123/main.py"):
            fake_sftp.files["/tmp/ws-123/artifacts/chart.png"] = b"PNGDATA"
            payload = base64.b64encode(b'{"present":true,"value":{"message":"hello ssh"},"type":"json"}').decode("ascii")
            return f"debug line\n{RESULT_MARKER_PREFIX}{payload}\n", "", 0
        if command.startswith("rm -rf "):
            return "", "", 0
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr(provider, "_run_remote_command", _run_remote_command)

    instance = provider.create_instance("python")
    result = provider.execute_code(
        instance.instance_id,
        'def main() -> dict:\n    return {"message": "hello ssh"}\n',
        "python",
        timeout=5,
    )
    provider.destroy_instance(instance.instance_id)

    assert result.exit_code == 0
    assert result.stdout == "debug line\n"
    assert result.metadata["result_present"] is True
    assert result.metadata["result_value"] == {"message": "hello ssh"}
    assert result.metadata["artifacts"] == [
        {
            "name": "chart.png",
            "content_b64": base64.b64encode(b"PNGDATA").decode("ascii"),
            "mime_type": "image/png",
            "size": 7,
        }
    ]
    assert "cd /tmp/ws-123 && python3 /tmp/ws-123/main.py" in executed_commands
    assert fake_sftp.closed is True
    assert fake_client.closed is True


def test_ssh_provider_propagates_timeouts():
    """验证 `测试 ssh 提供方 propagates timeouts` 场景的行为与断言结果保持一致。"""
    provider = _build_provider()
    provider._instances["instance-1"] = {
        "client": object(),
        "sftp": _FakeSFTP(),
        "remote_work_dir": "/tmp/ws-123",
        "language": "python",
    }

    def _timeout(*args, **kwargs):
        """执行 `timeout` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise TimeoutError("Execution timed out after 5 seconds")

    provider._run_remote_command = _timeout  # type: ignore[method-assign]

    with pytest.raises(TimeoutError, match="Execution timed out"):
        provider.execute_code(
            "instance-1",
            'def main() -> dict:\n    return {"ok": True}\n',
            "python",
            timeout=5,
        )
