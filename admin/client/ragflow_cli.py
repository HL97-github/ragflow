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
管理端 CLI 交互入口
================================================================================

【这个文件是干什么的？】
  这个文件实现管理端 CLI 的交互入口，负责解析连接参数、建立会话、
  接收用户输入，并把文本命令交给 Lark 解析器和执行客户端处理。

【在项目中的角色】
  - 作为 `ragflow-cli` 启动后的主入口，负责单条命令模式和交互模式的切换。
  - 组织登录鉴权、历史记录、命令读取、命令解析和结果展示等流程。
  - 把人类输入的文本命令衔接到 `parser.py` 和 `ragflow_client.py`。

【几个初学者需要知道的概念】
  - `RAGFlowCLI` 是基于 `cmd.Cmd` 的交互式命令行外壳。
  - `main()` 负责解析主机、端口、账号等启动参数，并决定运行模式。
  - 命令文本会先经过 Lark 解析，再交给 `RAGFlowClient` 执行。
  - 登录过程中会处理密码输入、加密和会话令牌保存等细节。

【谁调用它？】
  - 终端中直接启动 `ragflow-cli` 时，会以这里的 `main()` 作为入口。
  - 文件内部会调用 `parser.py` 的语法定义与转换器，以及
    `ragflow_client.py` 的命令执行能力。
================================================================================
"""

import sys
import argparse
import base64
import getpass
import os
import atexit
import readline
from cmd import Cmd
from typing import Any, Dict, List

import requests
import warnings
from Cryptodome.Cipher import PKCS1_v1_5 as Cipher_pkcs1_v1_5
from Cryptodome.PublicKey import RSA
from lark import Lark, Tree
from parser import GRAMMAR, RAGFlowCLITransformer
from http_client import HttpClient
from ragflow_client import RAGFlowClient, run_command
from user import login_user

warnings.filterwarnings("ignore", category=getpass.GetPassWarning)


def encrypt(input_string):
    """
    做什么：
        使用内置公钥加密输入字符串。
    
    参数：
        input_string: 需要加密或编码的原始字符串。
    
    返回：
        加密后的 Base64 字符串。
    """
    pub = "-----BEGIN PUBLIC KEY-----\nMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEArq9XTUSeYr2+N1h3Afl/z8Dse/2yD0ZGrKwx+EEEcdsBLca9Ynmx3nIB5obmLlSfmskLpBo0UACBmB5rEjBp2Q2f3AG3Hjd4B+gNCG6BDaawuDlgANIhGnaTLrIqWrrcm4EMzJOnAOI1fgzJRsOOUEfaS318Eq9OVO3apEyCCt0lOQK6PuksduOjVxtltDav+guVAA068NrPYmRNabVKRNLJpL8w4D44sfth5RvZ3q9t+6RTArpEtc5sh5ChzvqPOzKGMXW83C95TxmXqpbK6olN4RevSfVjEAgCydH6HN6OhtOQEcnrU97r9H0iZOWwbw3pVrZiUkuRD1R56Wzs2wIDAQAB\n-----END PUBLIC KEY-----"
    pub_key = RSA.importKey(pub)
    cipher = Cipher_pkcs1_v1_5.new(pub_key)
    cipher_text = cipher.encrypt(base64.b64encode(input_string.encode("utf-8")))
    return base64.b64encode(cipher_text).decode("utf-8")


def encode_to_base64(input_string):
    """
    做什么：
        把输入字符串编码为 Base64 文本。
    
    参数：
        input_string: 需要加密或编码的原始字符串。
    
    返回：
        Base64 编码后的字符串。
    """
    base64_encoded = base64.b64encode(input_string.encode("utf-8"))
    return base64_encoded.decode("utf-8")


class RAGFlowCLI(Cmd):
    """
    做什么：
        提供 ragflow-cli 的交互式命令行外壳与执行入口。
    
    参数：
        无。
    
    返回：
        无；该文档字符串描述的是类型本身，实例返回值见其方法说明。
    """
    def __init__(self):
        """
        做什么：
            初始化 CLI 解析器、历史记录与会话状态。
        
        参数：
            无。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        super().__init__()
        self.parser = Lark(GRAMMAR, start="start", parser="lalr", transformer=RAGFlowCLITransformer())
        self.command_history = []
        self.account = "admin@ragflow.io"
        self.account_password: str = "admin"
        self.session = requests.Session()
        self.host: str = ""
        self.port: int = 0
        self.mode: str = "admin"
        self.ragflow_client = None
        # 用于持久化 readline 历史记录的文件
        self.history_file = os.path.expanduser("~/.ragflow_cli_history")
        # 加载已有的历史记录
        self._load_history()
        # 注册退出清理逻辑，在结束时保存历史记录
        atexit.register(self._save_history)

    intro = r"""Type "\h" for help."""
    prompt = "ragflow> "

    def onecmd(self, command: str) -> bool:
        """
        做什么：
            执行单条命令，并根据结果决定是否退出 CLI。
        
        参数：
            command: 解析后的命令字典。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        try:
            result = self.parse_command(command)

            if isinstance(result, dict):
                if "type" in result and result.get("type") == "empty":
                    return False

            self.execute_command(result)

            if isinstance(result, Tree):
                return False

            if result.get("type") == "meta" and result.get("command") in ["q", "quit", "exit"]:
                return True

        except KeyboardInterrupt:
            print("\nUse '\\q' to quit")
        except EOFError:
            print("\nGoodbye!")
            return True
        return False

    def emptyline(self) -> bool:
        """
        做什么：
            忽略空行输入，避免重复执行上一条命令。
        
        参数：
            无。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        return False

    def default(self, line: str) -> bool:
        """
        做什么：
            把未匹配到的输入交给统一命令入口处理。
        
        参数：
            line: 待加密的单行字符串。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        return self.onecmd(line)

    def parse_command(self, command_str: str) -> dict[str, str]:
        """
        做什么：
            解析用户输入的命令文本。
        
        参数：
            command_str: 用户输入的原始命令文本。
        
        返回：
            解析成功时返回命令字典，失败时返回错误字典。
        """
        if not command_str.strip():
            return {"type": "empty"}

        self.command_history.append(command_str)
        readline.add_history(command_str)

        try:
            result = self.parser.parse(command_str)
            return result
        except Exception as e:
            return {"type": "error", "message": f"Parse error: {str(e)}"}

    def verify_auth(self, arguments: dict, single_command: bool, auth: bool):
        """
        做什么：
            校验连接参数并在需要时执行登录鉴权。
        
        参数：
            arguments: 连接配置与鉴权参数字典。
            single_command: 是否以单条命令模式运行。
            auth: 是否需要先执行登录鉴权。
        
        返回：
            鉴权成功返回 `True`，失败返回 `False`。
        """
        server_type = arguments.get("type", "admin")
        http_client = HttpClient(arguments["host"], arguments["port"])
        if not auth:
            self.ragflow_client = RAGFlowClient(http_client, server_type)
            return True

        user_name = arguments["username"]
        attempt_count = 3
        if single_command:
            attempt_count = 1

        try_count = 0
        while True:
            try_count += 1
            if try_count > attempt_count:
                return False

            if single_command:
                user_password = arguments["password"]
            else:
                user_password = getpass.getpass(f"password for {user_name}: ").strip()

            try:
                token = login_user(http_client, server_type, user_name, user_password)
                http_client.login_token = token
                self.ragflow_client = RAGFlowClient(http_client, server_type)
                return True
            except Exception as e:
                print(str(e))
                print("Can't access server for login (connection failed)")

    def _format_service_detail_table(self, data):
        """
        做什么：
            把服务详情整理成便于表格打印的数据结构。
        
        参数：
            data: 需要整理、展示或打印的数据。
        
        返回：
            适合表格打印的列表或字典结构。
        """
        if isinstance(data, list):
            return data
        if not all([isinstance(v, list) for v in data.values()]):
            # 普通表格数据
            return data
        # 处理 task_executor 心跳映射，例如 {'name': [{'done': 2, 'now': timestamp1}, {'done': 3, 'now': timestamp2}]}
        task_executor_list = []
        for k, v in data.items():
            # 展示最新状态
            heartbeats = sorted(v, key=lambda x: x["now"], reverse=True)
            task_executor_list.append(
                {
                    "task_executor_name": k,
                    **heartbeats[0],
                }
                if heartbeats
                else {"task_executor_name": k}
            )
        return task_executor_list

    def _print_table_simple(self, data):
        """
        做什么：
            按简单表格格式打印列表或字典数据。
        
        参数：
            data: 需要整理、展示或打印的数据。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        if not data:
            print("No data to print")
            return
        if isinstance(data, dict):
            # 处理单行数据
            data = [data]

        columns = list(set().union(*(d.keys() for d in data)))
        columns.sort()
        col_widths = {}

        def get_string_width(text):
            """
            做什么：
                计算字符串在终端表格中的显示宽度。
            
            参数：
                text: 待计算显示宽度的文本。
            
            返回：
                字符串在终端中的显示宽度。
            """
            half_width_chars = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\t\n\r"
            width = 0
            for char in text:
                if char in half_width_chars:
                    width += 1
                else:
                    width += 2
            return width

        for col in columns:
            max_width = get_string_width(str(col))
            for item in data:
                value_len = get_string_width(str(item.get(col, "")))
                if value_len > max_width:
                    max_width = value_len
            col_widths[col] = max(2, max_width)

        # 生成分隔线
        separator = "+" + "+".join(["-" * (col_widths[col] + 2) for col in columns]) + "+"

        # 打印表头
        print(separator)
        header = "|" + "|".join([f" {col:<{col_widths[col]}} " for col in columns]) + "|"
        print(header)
        print(separator)

        # 打印数据行
        for item in data:
            row = "|"
            for col in columns:
                value = str(item.get(col, ""))
                if get_string_width(value) > col_widths[col]:
                    value = value[: col_widths[col] - 3] + "..."
                row += f" {value:<{col_widths[col] - (get_string_width(value) - len(value))}} |"
            print(row)

        print(separator)

    def _load_history(self):
        """
        做什么：
            从历史文件加载命令记录。
        
        参数：
            无。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        try:
            if os.path.exists(self.history_file):
                readline.read_history_file(self.history_file)
        except Exception:
            pass  # 忽略加载历史记录时的异常

    def _save_history(self):
        """
        做什么：
            把命令历史写回到历史文件。
        
        参数：
            无。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        try:
            readline.write_history_file(self.history_file)
        except Exception:
            pass  # 忽略保存历史记录时的异常

    def run_interactive(self, args):
        """
        做什么：
            启动交互式命令行会话。
        
        参数：
            args: 命令行原始参数列表。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        if self.verify_auth(args, single_command=False, auth=args["auth"]):
            print(r"""
                ____  ___   ______________                 ________    ____
               / __ \/   | / ____/ ____/ /___ _      __   / ____/ /   /  _/
              / /_/ / /| |/ / __/ /_  / / __ \ | /| / /  / /   / /    / /
             / _, _/ ___ / /_/ / __/ / / /_/ / |/ |/ /  / /___/ /____/ /
            /_/ |_/_/  |_\____/_/   /_/\____/|__/|__/   \____/_____/___/
            """)
            self.cmdloop()

        print("RAGFlow command line interface - Type '\\?' for help, '\\q' to quit")

    def run_single_command(self, args):
        """
        做什么：
            执行单条命令模式下的请求。
        
        参数：
            args: 命令行原始参数列表。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        if self.verify_auth(args, single_command=True, auth=args["auth"]):
            command = args["command"]
            result = self.parse_command(command)
            self.execute_command(result)

    def parse_connection_args(self, args: List[str]) -> Dict[str, Any]:
        """
        做什么：
            解析启动 CLI 时传入的连接参数。
        
        参数：
            args: 命令行原始参数列表。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        parser = argparse.ArgumentParser(description="RAGFlow CLI Client", add_help=False)
        parser.add_argument("-h", "--host", default="127.0.0.1", help="Admin or RAGFlow service host")
        parser.add_argument("-p", "--port", type=int, default=9381, help="Admin or RAGFlow service port")
        parser.add_argument("-w", "--password", default="admin", type=str, help="Superuser password")
        parser.add_argument("-t", "--type", default="admin", type=str, help="CLI mode, admin or user")
        parser.add_argument("-u", "--username", default=None, help="Username (email). In admin mode defaults to admin@ragflow.io, in user mode required.")
        parser.add_argument("command", nargs="?", help="Single command")
        try:
            parsed_args, remaining_args = parser.parse_known_args(args)
            # 根据运行模式决定用户名
            username = parsed_args.username
            if parsed_args.type == "admin":
                if username is None:
                    username = "admin@ragflow.io"

            if remaining_args:
                if remaining_args[0] == "command":
                    command_str = " ".join(remaining_args[1:]) + ";"
                    auth = True
                    if remaining_args[1] == "register":
                        auth = False
                    else:
                        if username is None:
                            print("Error: username (-u) is required in user mode")
                            return {"error": "Username required"}
                    return {"host": parsed_args.host, "port": parsed_args.port, "password": parsed_args.password, "type": parsed_args.type, "username": username, "command": command_str, "auth": auth}
                else:
                    return {"error": "Invalid command"}
            else:
                auth = True
                if username is None:
                    auth = False
                return {"host": parsed_args.host, "port": parsed_args.port, "type": parsed_args.type, "username": username, "auth": auth}
        except SystemExit:
            return {"error": "Invalid connection arguments"}

    def execute_command(self, parsed_command: Dict[str, Any]):
        """
        做什么：
            执行解析后的命令结构。
        
        参数：
            parsed_command: 解析后的命令结构或错误对象。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        command_dict: dict
        if isinstance(parsed_command, Tree):
            command_dict = parsed_command.children[0]
        else:
            if parsed_command["type"] == "error":
                print(f"Error: {parsed_command['message']}")
                return
            else:
                command_dict = parsed_command

        # print(f"已解析命令: {command_dict}")
        run_command(self.ragflow_client, command_dict)


def main():

    """
    做什么：
        作为脚本入口启动 CLI。
    
    参数：
        无。
    
    返回：
        无显式返回值。
    """
    cli = RAGFlowCLI()

    args = cli.parse_connection_args(sys.argv)
    if "error" in args:
        print("Error: Invalid connection arguments")
        return

    if "command" in args:
        # 单条命令模式
        # 用户模式下，API Key 或密码都可使用
        # 管理员模式下，只支持密码
        if "password" not in args:
            print("Error: password is missing")
            return

        cli.run_single_command(args)
    else:
        cli.run_interactive(args)


if __name__ == "__main__":
    main()
