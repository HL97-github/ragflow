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
【这个文件是干什么的？】
这个文件提供异步执行系统命令的公共工具函数。

【在项目中的角色】
它是 executor_manager 与外部系统命令之间的最薄一层封装，供容器管理、产物收集等模块统一调用，避免每个模块都自己处理子进程、超时和返回值解码。

【几个初学者需要知道的概念】
1. 子进程：这里会启动 `docker`、`tar` 等系统命令。
2. 异步 IO：等待命令执行结果时不会阻塞整个事件循环。
3. 超时控制：如果命令太久没结束，就主动杀掉进程，避免服务卡死。
4. 标准输出/标准错误：函数会统一把它们解码成字符串返回。

【谁调用它？】
`core.container` 和 `services.execution` 会频繁调用这里的 `async_run_command()` 来执行 Docker、文件打包和清理相关命令。
"""
import asyncio
from typing import Tuple


async def async_run_command(*args, timeout: float = 5) -> Tuple[int, str, str]:
    """以异步方式安全执行系统命令，并返回退出码、标准输出和标准错误。"""
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode is None:
            raise RuntimeError("Process finished but returncode is None")
        return proc.returncode, stdout.decode(), stderr.decode()
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError("Command timed out")
    except Exception as e:
        proc.kill()
        await proc.wait()
        raise e
