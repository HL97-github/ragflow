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
邮件发送工具
================================================================================

【这个文件是干什么的？】
这个文件实现发送邮件的外部工具，支持收件人、抄送、主题和 HTML 内容等常见邮件字段。
【在项目中的角色】
它让 Agent 不只会“回答”，还能把结果主动发送到邮箱，属于动作执行类工具。
【几个初学者需要知道的概念】
- SMTP 是发送邮件时常见的传输协议。
- 工具参数里既有运行时输入，也有固定的服务器配置。
- 发送结果会以布尔值和错误信息形式回写到工具输出。
【谁调用它？】
通常由办公自动化 Agent、通知型工作流，或 LLM 在获准执行外发动作时调用。
================================================================================
"""

import os
import time
from abc import ABC
import json
import smtplib
import logging
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from email.utils import formataddr

from agent.tools.base import ToolParamBase, ToolBase, ToolMeta
from common.connection_utils import timeout


class EmailParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "email",
            "description": "The email is a method of electronic communication for sending and receiving information through the Internet. This tool helps users to send emails to one person or to multiple recipients with support for CC, BCC, file attachments, and markdown-to-HTML conversion.",
            "parameters": {
                "to_email": {"type": "string", "description": "The target email address.", "default": "{sys.query}", "required": True},
                "cc_email": {"type": "string", "description": "The other email addresses needs to be send to. Comma splited.", "default": "", "required": False},
                "content": {"type": "string", "description": "The content of the email.", "default": "", "required": False},
                "subject": {"type": "string", "description": "The subject/title of the email.", "default": "", "required": False},
            },
        }
        super().__init__()
        # 固定配置参数
        self.smtp_server = ""  # SMTP 服务器地址
        self.smtp_port = 465  # SMTP 端口
        self.email = ""  # 发件人邮箱
        self.smtp_username = ""  # 可选的 SMTP 登录用户名，留空时回退到发件人邮箱
        self.password = ""  # 邮件授权码
        self.sender_name = ""  # 发件人名称

    def check(self):
        # 检查必填配置
        """处理 `check` 相关逻辑。"""
        self.check_empty(self.smtp_server, "SMTP Server")
        self.check_empty(self.email, "Email")
        self.check_empty(self.password, "Password")
        self.check_empty(self.sender_name, "Sender Name")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {
            "to_email": {"name": "To ", "type": "line"},
            "subject": {"name": "Subject", "type": "line", "optional": True},
            "cc_email": {"name": "CC To", "type": "line", "optional": True},
        }


class Email(ToolBase, ABC):
    """实现 `Email` 相关功能。"""
    component_name = "Email"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Email processing"):
            return

        if not kwargs.get("to_email"):
            self.set_output("success", False)
            return ""

        last_e = ""
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("Email processing"):
                return

            try:
                # 解析上游传入的 JSON 风格字段
                email_data = kwargs

                # 校验必填字段
                if "to_email" not in email_data:
                    self.set_output("_ERROR", "Missing required field: to_email")
                    self.set_output("success", False)
                    return False

                # 创建邮件对象
                msg = MIMEMultipart("alternative")

                # 正确处理发件人名称的编码
                msg["From"] = formataddr((str(Header(self._param.sender_name, "utf-8")), self._param.email))
                msg["To"] = email_data["to_email"]
                if email_data.get("cc_email"):
                    msg["Cc"] = email_data["cc_email"]
                msg["Subject"] = Header(email_data.get("subject", "No Subject"), "utf-8").encode()

                # 优先使用 email_data 中的正文，否则回退到默认内容
                email_content = email_data.get("content", "No content provided")
                msg.attach(MIMEText(email_content, "html", "utf-8"))

                # 连接 SMTP 服务器并发送邮件
                logging.info(f"Connecting to SMTP server {self._param.smtp_server}:{self._param.smtp_port}")

                if self.check_if_canceled("Email processing"):
                    return

                context = ssl.create_default_context()
                if int(self._param.smtp_port) == 465:
                    server = smtplib.SMTP_SSL(self._param.smtp_server, self._param.smtp_port, timeout=10, context=context)
                else:
                    server = smtplib.SMTP(self._param.smtp_server, self._param.smtp_port, timeout=10)

                with server:
                    server.ehlo()
                    if int(self._param.smtp_port) != 465:
                        server.starttls(context=context)
                        server.ehlo()

                    # 登录 SMTP 服务器
                    smtp_username = self._param.smtp_username or self._param.email
                    logging.info(f"Attempting to login with username: {smtp_username}")
                    server.login(smtp_username, self._param.password)

                    # 整理全部收件人列表
                    recipients = [email_data["to_email"]]
                    if email_data.get("cc_email"):
                        recipients.extend(email_data["cc_email"].split(","))

                    # 发送邮件
                    logging.info(f"Sending email to recipients: {recipients}")

                    if self.check_if_canceled("Email processing"):
                        return

                    try:
                        server.send_message(msg, self._param.email, recipients)
                        success = True
                    except Exception as e:
                        logging.error(f"Error during send_message: {str(e)}")
                        # 如果 `send_message` 失败，则尝试备用发送方式
                        server.sendmail(self._param.email, recipients, msg.as_string())
                        success = True

                    try:
                        server.quit()
                    except Exception as e:
                        # 关闭连接时报错时忽略，因为这不影响邮件是否已发送
                        logging.warning(f"Non-fatal error during connection close: {str(e)}")

                self.set_output("success", success)
                return success

            except json.JSONDecodeError:
                error_msg = "Invalid JSON format in input"
                logging.error(error_msg)
                self.set_output("_ERROR", error_msg)
                self.set_output("success", False)
                return False

            except smtplib.SMTPAuthenticationError:
                error_msg = "SMTP Authentication failed. Please check your SMTP username(email) and authorization code."
                logging.error(error_msg)
                self.set_output("_ERROR", error_msg)
                self.set_output("success", False)
                return False

            except smtplib.SMTPConnectError:
                error_msg = f"Failed to connect to SMTP server {self._param.smtp_server}:{self._param.smtp_port}"
                logging.error(error_msg)
                last_e = error_msg
                time.sleep(self._param.delay_after_error)

            except smtplib.SMTPException as e:
                error_msg = f"SMTP error occurred: {str(e)}"
                logging.error(error_msg)
                last_e = error_msg
                time.sleep(self._param.delay_after_error)

            except Exception as e:
                error_msg = f"Unexpected error: {str(e)}"
                logging.error(error_msg)
                self.set_output("_ERROR", error_msg)
                self.set_output("success", False)
                return False

        if last_e:
            self.set_output("_ERROR", str(last_e))
            return False

        assert False, self.output()

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        inputs = self.get_input()
        return """
To: {}
Subject: {}
Your email is on its way—sit tight!
""".format(inputs.get("to_email", "-_-!"), inputs.get("subject", "-_-!"))
