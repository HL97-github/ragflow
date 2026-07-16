"""
================================================================================
WhatsApp 网关进程管理器（按需托管本地 gateway 辅助服务）
================================================================================

【这个文件是干什么的？】
  管理 WhatsApp gateway 辅助进程的启停、依赖安装与运行状态同步。它不会直接处理
  聊天消息，而是确保 `api/channels/whatsapp/channel.py` 依赖的本地 Node.js 网关
  能在需要时启动，在不需要时停止。

【在项目中的角色】
  - 它是 WhatsApp 渠道背后的运行支撑模块。
  - `bootstrap.py` 会根据当前是否存在启用中的 WhatsApp 渠道，调用这里同步 gateway 进程状态。

【几个初学者需要知道的概念】
  - 辅助进程：Python 主进程之外再拉起的一个 Node.js 服务，用来桥接 WhatsApp 协议。
  - 按需运行：只有当系统里真的启用了 WhatsApp 渠道时，才需要启动这个 gateway。
  - 自动安装依赖：若启用自动安装且 `node_modules` 不存在，会尝试执行 `npm install`。

【谁调用它？】
  - `api.channels.bootstrap` 会调用 `sync_whatsapp_gateway()`。
  - `api.channels.whatsapp.channel` 依赖该 gateway 提供的 HTTP / WebSocket 接口完成消息桥接。
================================================================================
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

LOGGER = logging.getLogger(__name__)
_missing_command_warned = False
_deps_install_warned = False


def _env_flag(name: str, default: bool = False) -> bool:
    """处理envflag。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_gateway_command() -> list[str]:
    """处理defaultgatewaycommand。"""
    raw = os.getenv("WHATSAPP_GATEWAY_COMMAND", "").strip()
    if raw:
        return shlex.split(raw)
    gateway_entry = Path(__file__).resolve().parent / "gateway-node" / "index.js"
    node = shutil.which("node")
    if node and gateway_entry.exists():
        return [node, str(gateway_entry)]
    return []


def _gateway_dir() -> Path:

    """处理gatewaydir。"""
    return Path(__file__).resolve().parent / "gateway-node"


@dataclass
class WhatsAppGatewayConfig:
    command: list[str]
    cwd: str
    enabled: bool


class WhatsAppGatewayRuntime:
    def __init__(self) -> None:
        """初始化实例。"""
        self._process: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._install_lock = asyncio.Lock()
        self._sync_generation = 0

    def _config(self) -> WhatsAppGatewayConfig:
        """处理配置。"""
        workdir = os.getenv("WHATSAPP_GATEWAY_WORKDIR", "").strip()
        return WhatsAppGatewayConfig(
            command=_default_gateway_command(),
            cwd=workdir or str(_gateway_dir()),
            enabled=_env_flag("WHATSAPP_GATEWAY_ENABLED", True),
        )

    def is_running(self) -> bool:

        """判断是否满足running。"""
        return bool(self._process and self._process.returncode is None)

    async def sync(self, enabled: bool) -> None:
        """同步相关数据。"""
        cfg = self._config()
        should_run = bool(enabled and cfg.enabled and cfg.command)
        async with self._lock:
            self._sync_generation += 1
            generation = self._sync_generation
            if not should_run:
                await self._stop_locked()
                return
            if self.is_running():
                return

        await self._ensure_dependencies(cfg)

        async with self._lock:
            if generation != self._sync_generation:
                return
            if not should_run:
                await self._stop_locked()
                return
            await self._start_locked(cfg)

    async def _ensure_dependencies(self, cfg: WhatsAppGatewayConfig) -> None:
        """确保dependencies。"""
        global _deps_install_warned
        if not _env_flag("WHATSAPP_GATEWAY_AUTO_INSTALL", True):
            return

        async with self._install_lock:
            gateway_dir = Path(cfg.cwd)
            node_modules = gateway_dir / "node_modules"
            if node_modules.exists():
                return

            npm = shutil.which("npm")
            if not npm:
                if not _deps_install_warned:
                    LOGGER.warning("npm is not available; WhatsApp gateway dependencies cannot be installed automatically")
                    _deps_install_warned = True
                return

            package_json = gateway_dir / "package.json"
            if not package_json.exists():
                LOGGER.warning("WhatsApp gateway package.json not found in %s", gateway_dir)
                return

            LOGGER.info("installing WhatsApp gateway dependencies in %s", gateway_dir)
            proc = await asyncio.create_subprocess_exec(
                npm,
                "install",
                "--no-fund",
                "--no-audit",
                cwd=str(gateway_dir),
            )
            try:
                code = await asyncio.wait_for(proc.wait(), timeout=300)
            except asyncio.TimeoutError as ex:
                proc.kill()
                await proc.wait()
                raise RuntimeError("npm install timed out after 300s") from ex
            if code != 0:
                raise RuntimeError(f"npm install failed with exit code {code}")
            _deps_install_warned = False

    async def _start_locked(self, cfg: WhatsAppGatewayConfig) -> None:
        """处理startlocked。"""
        global _missing_command_warned
        if self.is_running():
            return
        if not cfg.command:
            if not _missing_command_warned:
                LOGGER.warning("WhatsApp gateway command is not configured; gateway will not start")
                _missing_command_warned = True
            return
        _missing_command_warned = False

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        LOGGER.info("starting WhatsApp gateway: %s", " ".join(cfg.command))
        self._process = await asyncio.create_subprocess_exec(
            *cfg.command,
            cwd=cfg.cwd,
            env=env,
        )

    async def _stop_locked(self) -> None:
        """处理stoplocked。"""
        proc = self._process
        if proc is None:
            return

        if proc.returncode is None:
            LOGGER.info("stopping WhatsApp gateway")
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                LOGGER.warning("WhatsApp gateway did not stop in time; killing it")
                proc.kill()
                await proc.wait()
            except Exception:
                LOGGER.debug("WhatsApp gateway stop failed", exc_info=True)

        self._process = None


_gateway_runtime = WhatsAppGatewayRuntime()


async def sync_whatsapp_gateway(enabled: bool) -> None:

    """同步whatsappgateway。"""
    await _gateway_runtime.sync(enabled)
