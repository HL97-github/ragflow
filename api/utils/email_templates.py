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
可复用的邮件正文模板注册表
================================================================================

【这个文件是干什么的？】
  存放邀请入队、密码重置验证码等邮件的文本模板，以及按 key 查找的字典
  ``EMAIL_TEMPLATES``。模板字符串用 ``{{变量}}`` 占位，由渲染引擎填入。

【在项目中的角色】
  - `api/utils/web_utils.py` 的 ``send_email_html`` 通过 template_key 取模板再发信。

【几个初学者需要知道的概念】
  - Jinja 风格占位：`{{email}}` 会在渲染时替换成实际邮箱。
  - 注册表模式：用 dict 把「短名字 → 模板全文」集中管理，避免散落在业务代码里。

【谁调用它？】
  - 发邮件用工具函数；不要在业务里硬编码整封邮件正文。
================================================================================
"""

# Invitation email template
INVITE_EMAIL_TMPL = """
Hi {{email}},
{{inviter}} has invited you to join their team (ID: {{tenant_id}}).
Click the link below to complete your registration:
{{invite_url}}
If you did not request this, please ignore this email.
"""

# Password reset code template
RESET_CODE_EMAIL_TMPL = """
Hello,
Your password reset code is: {{ code }}
This code will expire in {{ ttl_min }} minutes.
"""

# Template registry：key 传给 send_email_html(template_key=...)
EMAIL_TEMPLATES = {
    "invite": INVITE_EMAIL_TMPL,
    "reset_code": RESET_CODE_EMAIL_TMPL,
}
