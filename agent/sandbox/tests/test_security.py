"""
================================================================================
Sandbox 安全规则测试（验证危险代码能被拦截）
================================================================================

【这个文件是干什么的？】
  用单元测试直接覆盖 Sandbox 的代码安全分析器，确认危险导入、危险函数调用、
  JavaScript 子进程与文件访问等行为会被识别并拒绝。

【在项目中的角色】
  - 它验证的是“执行前静态拦截”这一层，不是 provider 真正跑代码的执行层。
  - 当安全规则、AST 访问逻辑或正则规则被改动时，这里能帮助防止回归。

【几个初学者需要知道的概念】
  - 安全分析器通常先在代码真正运行前做一轮静态检查。
  - 这里的 `SupportLanguage` 用来告诉分析器按 Python 还是 Node.js 规则检查。
  - 测试名里出现的 rejected，意思是“应该被拒绝执行”。

【谁调用它？】
  - `pytest`
  - 调整 `executor_manager/services/security.py` 时的开发者
================================================================================
"""

#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
import sys
from pathlib import Path


EXECUTOR_MANAGER_ROOT = Path(__file__).resolve().parents[1] / "executor_manager"
if str(EXECUTOR_MANAGER_ROOT) not in sys.path:
    sys.path.insert(0, str(EXECUTOR_MANAGER_ROOT))

from models.enums import SupportLanguage  # noqa: E402
from services.security import analyze_code_security  # noqa: E402


def test_javascript_child_process_is_rejected():
    """测试 `javascript_child_process_is_rejected` 场景。"""
    is_safe, issues = analyze_code_security(
        "const cp = require('child_process'); async function main() { return 'ok'; }",
        SupportLanguage.NODEJS,
    )

    assert is_safe is False
    assert any("child_process" in issue for issue, _ in issues)


def test_javascript_eval_is_rejected():
    """测试 `javascript_eval_is_rejected` 场景。"""
    is_safe, issues = analyze_code_security(
        "async function main() { return eval('1+1'); }",
        SupportLanguage.NODEJS,
    )

    assert is_safe is False
    assert any("eval" in issue.lower() for issue, _ in issues)


def test_javascript_child_process_template_literal_is_rejected():
    """模板字符串反引号不能绕过原本只盯单双引号的检测规则。"""
    is_safe, issues = analyze_code_security(
        "const cp = require(`child_process`); async function main() { return 'ok'; }",
        SupportLanguage.NODEJS,
    )

    assert is_safe is False
    assert any("child_process" in issue for issue, _ in issues)


def test_javascript_fs_template_literal_is_rejected():
    """测试 `javascript_fs_template_literal_is_rejected` 场景。"""
    is_safe, issues = analyze_code_security(
        "const fs = require(`fs`); async function main() { return fs.readFileSync('/etc/passwd', 'utf8'); }",
        SupportLanguage.NODEJS,
    )

    assert is_safe is False
    assert any("fs" in issue for issue, _ in issues)


def test_python_builtins_import_is_rejected():
    """`builtins` 模块能拿到 `eval/exec`，因此必须被拦截。"""
    is_safe, issues = analyze_code_security(
        "import builtins\ndef main():\n    builtins.eval('1+1')",
        SupportLanguage.PYTHON,
    )

    assert is_safe is False
    # 这里要钉住失败原因：必须是命中了 `DANGEROUS_IMPORTS` 里的 `builtins`，
    # 不能只是因为别的解析错误碰巧失败。
    assert any("builtins" in issue for issue, _ in issues), f"expected an issue mentioning 'builtins', got {issues!r}"


def test_python_attribute_eval_call_is_rejected():
    """像 `builtins.exec` 这样的属性式危险调用，也必须被识别出来。"""
    is_safe, issues = analyze_code_security(
        "import builtins\ndef main():\n    builtins.exec('import os')",
        SupportLanguage.PYTHON,
    )

    assert is_safe is False
    # 同样要钉住失败原因：这里希望命中 `visit_Call` 里处理 `ast.Attribute`
    # 的分支，确认为 `exec` 调用被拦住，而不是前面的 `import builtins`
    # 先一步触发了别的错误。这样一旦属性分支回退，这个测试就会立刻报警。
    assert any("exec" in issue for issue, _ in issues), f"expected an issue mentioning 'exec', got {issues!r}"


def test_javascript_safe_code_still_passes():
    """测试 `javascript_safe_code_still_passes` 场景。"""
    is_safe, issues = analyze_code_security(
        "async function main(args) { return { answer: args.value ?? null }; }",
        SupportLanguage.NODEJS,
    )

    assert is_safe is True
    assert issues == []
