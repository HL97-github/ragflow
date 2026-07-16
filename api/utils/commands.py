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
Flask/Quart CLI 管理命令：重置密码 / 重置邮箱
================================================================================

【这个文件是干什么的？】
  注册两条命令行命令，运维可在服务器上交互式改用户密码或邮箱，
  不必改数据库手工 SQL。

【在项目中的角色】
  - `register_commands(app)` 把命令挂到 Quart 应用的 ``app.cli`` 上。
  - 密码流程：明文 → Base64 → generate_password_hash，与前端口径对齐。

【几个初学者需要知道的概念】
  - click：写命令行工具的库；`@click.command` / `@click.option` 声明参数。
  - Quart/Flask CLI：可用类似 `flask reset-password` 的方式调用（具体入口取决于项目脚本）。
  - werkzeug.security.generate_password_hash：带盐的密码哈希，不要存明文。

【谁调用它？】
  - 应用工厂/启动代码调用 register_commands；运维人员用 CLI 交互执行。
================================================================================
"""

import base64
import click
import re

from quart import Quart
from werkzeug.security import generate_password_hash

from api.db.services import UserService


@click.command('reset-password', help='Reset the account password.')
@click.option('--email', prompt=True, help='The email address of the account whose password you need to reset')
@click.option('--new-password', prompt=True, help='the new password.')
@click.option('--password-confirm', prompt=True, help='the new password confirm.')
def reset_password(email, new_password, password_confirm):
    """交互式重置指定邮箱账号的密码。"""
    if str(new_password).strip() != str(password_confirm).strip():
        click.echo(click.style('sorry. The two passwords do not match.', fg='red'))
        return
    user = UserService.query(email=email)
    if not user:
        click.echo(click.style('sorry. The Email is not registered!.', fg='red'))
        return
    # 与前端一致：先 Base64，再哈希入库
    encode_password = base64.b64encode(new_password.encode('utf-8')).decode('utf-8')
    password_hash = generate_password_hash(encode_password)
    user_dict = {
        'password': password_hash
    }
    UserService.update_user(user[0].id,user_dict)
    click.echo(click.style('Congratulations! Password has been reset.', fg='green'))


@click.command('reset-email', help='Reset the account email.')
@click.option('--email', prompt=True, help='The old email address of the account whose email you need to reset')
@click.option('--new-email', prompt=True, help='the new email.')
@click.option('--email-confirm', prompt=True, help='the new email confirm.')
def reset_email(email, new_email, email_confirm):
    """交互式把账号邮箱改成新地址（含格式与冲突校验）。"""
    if str(new_email).strip() != str(email_confirm).strip():
        click.echo(click.style('Sorry, new email and confirm email do not match.', fg='red'))
        return
    if str(new_email).strip() == str(email).strip():
        click.echo(click.style('Sorry, new email and old email are the same.', fg='red'))
        return
    user = UserService.query(email=email)
    if not user:
        click.echo(click.style('sorry. the account: [{}] not exist .'.format(email), fg='red'))
        return
    if not re.match(r"^[\w\._-]+@([\w_-]+\.)+[\w-]{2,4}$", new_email):
        click.echo(click.style('sorry. {} is not a valid email. '.format(new_email), fg='red'))
        return
    new_user = UserService.query(email=new_email)
    if new_user:
        click.echo(click.style('sorry. the account: [{}] is exist .'.format(new_email), fg='red'))
        return
    user_dict = {
        'email': new_email
    }
    UserService.update_user(user[0].id,user_dict)
    click.echo(click.style('Congratulations!, email has been reset.', fg='green'))


def register_commands(app: Quart):
    """把本文件中的 click 命令注册到 Quart 应用的 CLI。"""
    app.cli.add_command(reset_password)
    app.cli.add_command(reset_email)
