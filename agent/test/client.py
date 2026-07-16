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
这个文件提供一个最简单的命令行测试客户端，用来读取 DSL 文件、创建 `…
================================================================================

【这个文件是干什么的？】
  - 这个文件提供一个最简单的命令行测试客户端，用来读取 DSL 文件、创建 `Canvas`，然后在终端里循环向 agent 发送问题。

【在项目中的角色】
  - 它是面向开发者的手工调试入口，帮助大家在不经过完整 Web 界面的情况下，直接验证 agent 画布执行链路。

【几个初学者需要知道的概念】
  - DSL：这里的 JSON 文件描述了 agent/canvas 的节点与执行流程，相当于工作流定义。
  - Canvas：可以把它理解为一次 agent 工作流运行时的执行容器，负责按 DSL 驱动各组件工作。
  - Prologue：有些工作流会先给出开场白或系统提示，客户端会优先把这段内容打印出来。
  - 流式输出：如果节点按片段返回结果，终端会边生成边打印，便于观察执行过程。

【谁调用它？】
  - 主要由开发者在本地命令行直接运行，用于学习、调试或手工验证 agent 工作流。
================================================================================
"""
import argparse
import os
from agent.canvas import Canvas
from common import settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 默认读取测试目录下的示例 DSL，便于直接启动一个最小可运行案例。
    dsl_default_path = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "dsl_examples",
        "retrieval_and_generate.json",
    )
    parser.add_argument("-s", "--dsl", default=dsl_default_path, help="input dsl", action="store", required=True)
    parser.add_argument("-t", "--tenant_id", default=False, help="Tenant ID", action="store", required=True)
    parser.add_argument("-m", "--stream", default=False, help="Stream output", action="store_true", required=False)
    args = parser.parse_args()

    settings.init_settings()
    # 根据 DSL 与租户信息创建一次画布运行实例。
    canvas = Canvas(open(args.dsl, "r").read(), args.tenant_id)
    if canvas.get_prologue():
        print(f"==================== Bot =====================\n>    {canvas.get_prologue()}", end="")
    query = ""
    while True:
        # 每轮对话前重置运行状态，避免上一次执行残留影响当前提问。
        canvas.reset(True)
        query = input("\n==================== User =====================\n> ")
        ans = canvas.run(query=query)
        print("==================== Bot =====================\n>    ", end="")
        # 逐段打印结果，更适合观察 agent 的流式返回行为。
        for ans in canvas.run(query=query):
            print(ans, end="\n", flush=True)

        print(canvas.path)
