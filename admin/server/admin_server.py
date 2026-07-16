"""
================================================================================
管理端服务启动入口
================================================================================

【这个文件是干什么的？】
  负责创建 Flask 管理端应用、注册蓝图、初始化登录态与系统配置，
  然后以独立进程方式启动 admin 服务。
【在项目中的角色】
  - `admin/server/` 的实际启动脚本
  - 将鉴权、默认管理员初始化、配置加载串起来
  - 与主 API 分离，专门面向用户/角色/租户运维场景
【几个初学者需要知道的概念】
  - Blueprint：Flask 中用于组织路由的一层模块化封装
  - LoginManager：`flask_login` 提供的登录态管理器
  - Session：这里使用文件型会话保存登录状态
【谁调用它？】
  - 管理端服务启动命令
  - 运维脚本或容器启动流程
================================================================================
"""
#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  采用 Apache License 2.0 许可证（下称“许可证”）；
#  除非遵守该许可证，否则你不能使用此文件。
#  你可以在以下地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，本软件按“原样”分发，
#  不附带任何明示或暗示担保或条件。
#  许可证中关于权限和限制的具体语言同样适用于此文件。
#

import time

start_ts = time.time()

import os
import signal
import logging
import threading
import faulthandler

from flask import Flask
from flask_login import LoginManager
from werkzeug.serving import run_simple
from routes import admin_bp
from common.log_utils import init_root_logger
from common.constants import SERVICE_CONF
from common.config_utils import show_configs
from common import settings
from config import load_configurations, SERVICE_CONFIGS
from auth import init_default_admin, setup_auth
from flask_session import Session
from common.versions import get_ragflow_version

stop_event = threading.Event()

if __name__ == "__main__":
    faulthandler.enable()
    init_root_logger("admin_service")
    logging.info(r"""
        ____  ___   ______________                 ___       __          _
       / __ \/   | / ____/ ____/ /___ _      __   /   | ____/ /___ ___  (_)___
      / /_/ / /| |/ / __/ /_  / / __ \ | /| / /  / /| |/ __  / __ `__ \/ / __ \
     / _, _/ ___ / /_/ / __/ / / /_/ / |/ |/ /  / ___ / /_/ / / / / / / / / / /
    /_/ |_/_/  |_\____/_/   /_/\____/|__/|__/  /_/  |_\__,_/_/ /_/ /_/_/_/ /_/
    """)

    app = Flask(__name__)
    app.register_blueprint(admin_bp)
    app.config["SESSION_PERMANENT"] = False
    app.config["SESSION_TYPE"] = "filesystem"
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 1024 * 1024 * 1024))
    Session(app)
    logging.info(f"RAGFlow admin version: {get_ragflow_version()}")
    show_configs()
    login_manager = LoginManager()
    login_manager.init_app(app)
    settings.init_settings()
    setup_auth(login_manager)
    init_default_admin()
    SERVICE_CONFIGS.configs = load_configurations(SERVICE_CONF)

    try:
        logging.info(f"RAGFlow admin is ready after {time.time() - start_ts}s initialization.")
        run_simple(
            hostname="0.0.0.0",
            port=9381,
            application=app,
            threaded=True,
            use_reloader=False,
            use_debugger=False,
        )
    except Exception as e:
        logging.exception(f"Unhandled exception: {e}")
        stop_event.set()
        time.sleep(1)
        os.kill(os.getpid(), signal.SIGKILL)
