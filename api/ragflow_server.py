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
RAGFlow 主程序入口（你可以把它理解成「后端服务的 main 函数」）
================================================================================

【这个文件是干什么的？】
  当你运行 `python api/ragflow_server.py` 时，Python 会执行这个文件。
  它的工作就像餐厅开门营业前的准备流程：
    1. 打开日志、读取配置
    2. 连接并初始化数据库（MySQL）
    3. 加载各种功能模块（路由、插件）
    4. 启动一个 HTTP 服务器，等待前端/用户来访问 API
    5. 同时开一个后台小帮手，定期更新「文档解析进度」

【几个初学者需要知道的概念】
  - HTTP 服务：程序监听某个端口（默认 9380），接收浏览器或前端发来的请求。
  - Quart：类似 Flask 的 Python Web 框架，用来写 API 接口。
  - 线程 (threading)：让程序「同时做两件事」——主线程处理 HTTP 请求，
    后台线程每隔几秒更新文档进度。
  - Redis：一种内存数据库，这里用来放任务队列和分布式锁。
  - MCP：Model Context Protocol，一种让 AI 调用外部工具的协议。

【和本文件配合使用的其他程序（不在本文件里启动）】
  - api/apps/__init__.py       → 定义所有 API 路由（登录、上传、对话等）
  - rag/svr/task_executor.py   → 独立进程，负责解析 PDF、分块、写入向量库
  - docker 里的 MySQL/Redis/ES → 需要先启动这些基础服务

【阅读建议】
  先看文件最下面的 `if __name__ == '__main__':` 块，那是启动的主流程；
  再回头看上面的 `update_progress` 和 `signal_handler` 两个函数。
================================================================================
"""

# 最早打印一行，方便在终端里确认程序已经开始运行
print("Start RAGFlow server...")

import time

# time.time() 返回当前时间戳（从 1970 年算起的秒数），用来统计「启动花了多少秒」
start_ts = time.time()

import os  # 操作系统相关，比如读环境变量、杀进程

# ---------------------------------------------------------------------------
# 环境变量设置（在 import 其他库之前就要设好）
# ---------------------------------------------------------------------------
# os.environ 是一个字典，存着「环境变量」。
# setdefault(key, value)：如果 key 不存在才写入，存在则保持原值。
#
# 背景：项目里用到了 LiteLLM 这个库，它 import 时会尝试从 GitHub 下载
# 「各模型的价格表」。服务器没外网时会卡住。设为 "True" 就用本地缓存，不联网。
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import logging   # 写日志到文件/终端，比 print 更专业，可以分级别（info/error）
import signal    # 处理操作系统信号，比如用户按 Ctrl+C
import sys       # 系统相关，如 sys.exit() 退出程序
import threading # 多线程：一个进程里同时跑多段代码
import uuid      # 生成全球唯一的随机字符串，这里用来当「锁的编号」
import faulthandler  # 程序崩溃（如 C 扩展段错误）时自动打印 Python 调用栈

# ---------------------------------------------------------------------------
# 从项目其他模块 import 功能（每个 import 一句话说明）
# ---------------------------------------------------------------------------
from api.apps import app
# ↑ app 是 Quart 应用对象，相当于「整个网站/API 的容器」。
#   在 api/apps/__init__.py 里已经把所有接口（Blueprint）注册好了。

from api.db.runtime_config import RuntimeConfig
# ↑ 运行时配置的单例类，存 DEBUG 开关、HTTP 端口等，全局可访问。

from api.db.services.document_service import DocumentService
# ↑ 文档相关的业务逻辑，比如查文档列表、更新解析进度。

from common.file_utils import get_project_base_directory
# ↑ 获取项目根目录路径，打日志时用。

from common import settings
# ↑ 全局配置模块：数据库地址、Redis 地址、端口等，从配置文件读取。

from api.db.db_models import init_database_tables as init_web_db
# ↑ 在 MySQL 里创建/更新表结构（如果表不存在就建表）。

from api.db.init_data import init_web_data, init_superuser
# ↑ init_web_data：写入初始数据（如默认配置）
#   init_superuser：创建超级管理员账号（配合 --init-superuser 参数）

from common.versions import get_ragflow_version
# ↑ 读取当前 RAGFlow 版本号字符串。

from common.config_utils import show_configs
# ↑ 把当前读到的配置打印到日志，方便排查「连错数据库」等问题。

from common.mcp_tool_call_conn import shutdown_all_mcp_sessions
# ↑ 程序退出时，关闭所有 MCP 连接，避免资源泄漏。

from common.log_utils import init_root_logger
# ↑ 初始化日志系统（日志文件名、格式、级别等）。

from agent.plugin import GlobalPluginManager
# ↑ Agent 功能的插件管理器，可以加载自定义工具（如计算器插件）。

from rag.utils.redis_conn import RedisDistributedLock
# ↑ 基于 Redis 的「分布式锁」——多台服务器同时运行时，
#   保证同一时刻只有一个进程执行某段代码（见 update_progress 说明）。

# ---------------------------------------------------------------------------
# 全局变量
# ---------------------------------------------------------------------------

# threading.Event() 像一个「红绿灯」：
#   - stop_event.set()    → 亮红灯，告诉后台线程「该停了」
#   - stop_event.is_set() → 问「是不是红灯了？」
#   - stop_event.wait(6)  → 等 6 秒，期间如果 set() 了会提前醒来
stop_event = threading.Event()

# 从环境变量读取调试端口。例如：
#   $env:RAGFLOW_DEBUGPY_LISTEN = "5678"
# 然后可以用 VS Code / Cursor「附加到进程」进行断点调试。
# 没设置时默认为 "0"，表示不开启。
RAGFLOW_DEBUGPY_LISTEN = int(os.environ.get('RAGFLOW_DEBUGPY_LISTEN', "0"))


def update_progress():
    """
    【后台线程函数】定期刷新「文档解析进度」，让前端进度条能更新。

    为什么需要这个？
      文档解析是在另一个进程 task_executor 里做的，解析过程中会更新 MySQL
      里 task 表的 progress 字段。这个函数每隔 6 秒汇总 task 进度，
      写回 document 表，前端轮询 document 接口就能看到百分比。

    为什么用 Redis 锁？
      如果你启动了多个 ragflow_server 实例（多台机器或重复进程），
      不加锁的话每个实例都会去更新进度，浪费资源还可能冲突。
      RedisDistributedLock 相当于：谁先到 Redis 里「占座」，谁才能执行。

    代码结构说明：
      while not stop_event.is_set():  → 只要没收到「停止信号」就一直循环
      try / except / finally          → 标准异常处理：出错记日志，但循环不中断
    """
    # 每次循环用一个新的随机 ID 作为「锁的持有者身份」
    lock_value = str(uuid.uuid4())
    # timeout=60：如果 60 秒内没释放锁，锁自动过期，防止死锁
    redis_lock = RedisDistributedLock("update_progress", lock_value=lock_value, timeout=60)
    logging.info(f"update_progress lock_value: {lock_value}")

    while not stop_event.is_set():
        try:
            # acquire() 尝试获取锁，成功返回 True，别人占着就返回 False
            if redis_lock.acquire():
                # 真正干活的函数：遍历未完成的文档，汇总 task 进度
                DocumentService.update_progress()
                redis_lock.release()
        except Exception:
            # logging.exception 会打印完整错误堆栈，比 logging.error 更详细
            logging.exception("update_progress exception")
        finally:
            # finally 无论 try 里成功还是 except 捕获异常，都会执行
            try:
                redis_lock.release()  # 确保锁被释放
            except Exception:
                logging.exception("update_progress exception")
            # 睡 6 秒再下一轮；如果 stop_event.set() 了会提前结束等待
            stop_event.wait(6)


def signal_handler(sig, frame):
    """
    【信号处理函数】用户按 Ctrl+C 或系统发送 kill 命令时会被调用。

    参数 sig、frame 是 Python 规定的固定参数，一般不用管具体值。
    这里做「优雅退出」：先清理资源，再 sys.exit(0) 正常退出。
    """
    logging.info("Received interrupt signal, shutting down...")
    shutdown_all_mcp_sessions()  # 关闭 MCP 连接
    stop_event.set()             # 通知 update_progress 线程停止
    stop_event.wait(1)           # 给后台线程最多 1 秒时间收尾
    sys.exit(0)                  # 0 表示正常退出；非 0 表示异常退出


# =============================================================================
# 主程序入口
# =============================================================================
# `if __name__ == '__main__':` 的含义：
#   - 直接运行本文件时（python ragflow_server.py），__name__ 等于 '__main__'，会执行下面代码
#   - 被其他文件 import 时，__name__ 是模块名，下面代码不会执行
# 这样别的文件可以 `from api.ragflow_server import xxx` 而不会意外启动服务器。
if __name__ == '__main__':

    # ----- 第 1 步：基础初始化 -----
    faulthandler.enable()              # 崩溃时自动 dump 堆栈
    init_root_logger("ragflow_server") # 日志写入 ragflow_server.log 等

    # 打印 ASCII 艺术字 Logo（r 前缀表示原始字符串，反斜杠不转义）
    logging.info(r"""
        ____   ___    ______ ______ __
       / __ \ /   |  / ____// ____// /____  _      __
      / /_/ // /| | / / __ / /_   / // __ \| | /| / /
     / _, _// ___ |/ /_/ // __/  / // /_/ /| |/ |/ /
    /_/ |_|/_/  |_|\____//_/    /_/ \____/ |__/|__/

    """)
    logging.info(f'RAGFlow version: {get_ragflow_version()}')
    logging.info(f'project base: {get_project_base_directory()}')

    show_configs()              # 打印配置到日志
    settings.init_settings()    # 从 service_conf.yaml 等文件加载配置到内存
    settings.print_rag_settings()  # 打印 RAG 相关配置（向量库类型等）

    # ----- 第 2 步（可选）：远程调试 -----
    if RAGFLOW_DEBUGPY_LISTEN > 0:
        logging.info(f"debugpy listen on {RAGFLOW_DEBUGPY_LISTEN}")
        import debugpy  # 只在需要调试时才 import，避免没装 debugpy 时启动失败
        # 监听所有网卡的指定端口，IDE 可以连上来下断点
        debugpy.listen(("0.0.0.0", RAGFLOW_DEBUGPY_LISTEN))

    # ----- 第 3 步：数据库初始化 -----
    init_web_db()    # 建表（User、Document、Task 等）
    init_web_data()  # 插入必要的初始数据

    # ----- 第 4 步：解析命令行参数 -----
    # argparse 是 Python 标准库，用来处理 `python xxx.py --debug` 这类参数
    import argparse

    parser = argparse.ArgumentParser()
    # action="store_true"：加了 --version 就为 True，不加为 False
    parser.add_argument(
        "--version", default=False, help="RAGFlow version", action="store_true"
    )
    parser.add_argument(
        "--debug", default=False, help="debug mode", action="store_true"
    )
    parser.add_argument(
        "--init-superuser", default=False, help="init superuser", action="store_true"
    )
    args = parser.parse_args()  # 解析 sys.argv（命令行传入的参数列表）

    # 只查版本号就退出，不启动服务
    if args.version:
        print(get_ragflow_version())
        sys.exit(0)

    # 创建/重置超级管理员（运维脚本常用）
    if args.init_superuser:
        init_superuser()

    # 把 --debug 的结果存到全局 RuntimeConfig，后面会用来决定是否热重载
    RuntimeConfig.DEBUG = args.debug
    if RuntimeConfig.DEBUG:
        logging.info("run on debug mode")

    RuntimeConfig.init_env()  # 把版本号等写入 RuntimeConfig.ENV 字典
    RuntimeConfig.init_config(
        JOB_SERVER_HOST=settings.HOST_IP,
        HTTP_PORT=settings.HOST_PORT,
    )

    # ----- 第 5 步：加载 Agent 插件 -----
    # 扫描插件目录，注册自定义 LLM 工具等扩展功能
    GlobalPluginManager.load_plugins()

    # ----- 第 6 步：注册退出信号处理 -----
    # SIGINT  = 用户按 Ctrl+C
    # SIGTERM = 系统或 docker stop 发送的终止信号
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    def delayed_start_update_progress():
        """
        延迟 1 秒后再启动 update_progress 后台线程。

        为什么延迟？
          主线程刚完成大量初始化（数据库、插件），立刻再开线程抢 CPU/连接池
          可能不稳定。等 1 秒让 HTTP 服务先准备好。

        daemon=True 的含义：
          「守护线程」——主程序退出时，这个线程会被自动杀掉，不会拖住进程。
        """
        logging.info("Starting update_progress thread (delayed)")
        t = threading.Thread(target=update_progress, daemon=True)
        # target=update_progress 表示线程里执行的函数（不需要加括号）
        t.start()  # 启动线程，主线程继续往下走，不会等 update_progress 跑完

    # threading.Timer(秒数, 函数) = 多少秒后执行一次函数（只执行一次）
    #
    # debug 模式特殊处理：
    #   Quart/Werkzeug 的 use_reloader 会启动两个 Python 进程：
    #     - 父进程：监控文件变化
    #     - 子进程：真正处理请求（环境变量 WERKZEUG_RUN_MAIN=true）
    #   如果两个进程都开 update_progress 线程，会重复更新进度。
    #   所以 debug 时只在子进程里启动后台线程。
    if RuntimeConfig.DEBUG:
        if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
            threading.Timer(1.0, delayed_start_update_progress).start()
    else:
        threading.Timer(1.0, delayed_start_update_progress).start()

    # ----- 第 7 步：启动 HTTP 服务（程序会阻塞在这里，直到被 Ctrl+C 终止）-----
    try:
        logging.info(f"RAGFlow server is ready after {time.time() - start_ts}s initialization.")

        # app.run() 会进入事件循环，不断接收 HTTP 请求并交给 api/apps 里的路由处理
        # host：监听哪个 IP，0.0.0.0 表示本机所有网卡
        # port：端口号，前端/vite 代理默认连 9380
        # use_reloader：debug 时改代码自动重启（开发方便，生产应关闭）
        app.run(
            host=settings.HOST_IP,
            port=settings.HOST_PORT,
            use_reloader=RuntimeConfig.DEBUG,
            debug=False,
        )
    except Exception as e:
        logging.exception(f"Unhandled exception: {e}")
        stop_event.set()
        stop_event.wait(1)
        # SIGKILL 强制杀死当前进程（无法被捕获，确保异常时能彻底退出）
        os.kill(os.getpid(), signal.SIGKILL)
