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
这个文件负责对待执行代码做静态安全分析，目前分别提供 Python 的 AST 分析器和 JavaScript 的正则模式分析器。

【在项目中的角色】
它位于真正执行代码之前，是 executor_manager 的第一道安全闸门。它不能替代容器隔离，但可以提前拦住明显危险的导入、函数调用和访问模式，减少高风险代码进入沙箱的机会。

【几个初学者需要知道的概念】
1. AST：抽象语法树，把源码解析成结构化语法节点，适合做静态检查。
2. `ast.NodeVisitor`：Python 标准库里遍历 AST 的工具基类。
3. 静态分析：不运行代码，只看源码结构来判断潜在风险。
4. 多层防护：这里是“执行前检查”，容器和 seccomp 等是“执行时隔离”。

【谁调用它？】
`api.handlers.run_code_handler()` 在执行代码前会调用 `analyze_code_security()`；如果分析结果不安全，请求会直接被拒绝，不会进入 `services.execution`。
"""
import ast
import re
from typing import List, Tuple

from core.logger import logger
from models.enums import SupportLanguage


class SecurePythonAnalyzer(ast.NodeVisitor):
    """
    基于 AST 的 Python 安全分析器，用来检测常见的危险导入、危险调用和可疑语法模式。
    """

    DANGEROUS_IMPORTS = {"os", "subprocess", "sys", "shutil", "socket", "ctypes", "pickle", "threading", "multiprocessing", "asyncio", "http.client", "ftplib", "telnetlib", "builtins"}

    DANGEROUS_CALLS = {
        "eval",
        "exec",
        "open",
        "__import__",
        "compile",
        "input",
        "system",
        "popen",
        "remove",
        "rename",
        "rmdir",
        "chdir",
        "chmod",
        "chown",
        "getattr",
        "setattr",
        "globals",
        "locals",
        "shutil.rmtree",
        "subprocess.call",
        "subprocess.Popen",
        "ctypes",
        "pickle.load",
        "pickle.loads",
        "pickle.dump",
        "pickle.dumps",
    }

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.unsafe_items: List[Tuple[str, int]] = []

    def visit_Import(self, node: ast.Import):
        """检查是否导入了危险模块。"""
        for alias in node.names:
            if alias.name.split(".")[0] in self.DANGEROUS_IMPORTS:
                self.unsafe_items.append((f"Import: {alias.name}", node.lineno))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        """检查是否从危险模块里导入了符号。"""
        if node.module and node.module.split(".")[0] in self.DANGEROUS_IMPORTS:
            self.unsafe_items.append((f"From Import: {node.module}", node.lineno))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        """检查是否调用了危险函数。"""
        if isinstance(node.func, ast.Name) and node.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append((f"Call: {node.func.id}", node.lineno))
        elif isinstance(node.func, ast.Attribute) and node.func.attr in self.DANGEROUS_CALLS:
            # 把这种“对象.方法”形式的命中也写入日志，方便运维按统一关键词检索风险事件。
            logger.warning(
                "[SafeCheck] Attribute-style dangerous call detected: %s (line %s)",
                node.func.attr,
                node.lineno,
            )
            self.unsafe_items.append((f"Call: {node.func.attr}", node.lineno))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        """检查是否访问了危险模块上的属性。"""
        if isinstance(node.value, ast.Name) and node.value.id in self.DANGEROUS_IMPORTS:
            self.unsafe_items.append((f"Attribute Access: {node.value.id}.{node.attr}", node.lineno))
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp):
        """检查是否存在可能拼接危险命令的二元运算。"""
        # 这里能补充发现诸如 `eval("os." + "system")` 这类字符串拼接绕过写法。
        if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
            self.unsafe_items.append(("Possible unsafe string concatenation", node.lineno))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        """检查是否定义了与危险函数同名的函数，例如自定义 `eval`。"""
        if node.name in self.DANGEROUS_CALLS:
            self.unsafe_items.append((f"Function Definition: {node.name}", node.lineno))
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        """检查是否把危险名字赋值给变量，避免后续间接调用。"""
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in self.DANGEROUS_CALLS:
                self.unsafe_items.append((f"Assignment to dangerous variable: {target.id}", node.lineno))
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda):
        """检查 lambda 表达式里是否直接包含危险调用。"""
        if isinstance(node.body, ast.Call) and isinstance(node.body.func, ast.Name) and node.body.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("Lambda with dangerous function call", node.lineno))
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp):
        """检查列表推导式里是否存在危险调用。"""
        # 先遍历生成器部分，避免把推导式里的迭代逻辑漏掉。
        for elem in node.generators:
            if isinstance(elem, ast.comprehension):
                self.generic_visit(elem)

        if isinstance(node.elt, ast.Call) and isinstance(node.elt.func, ast.Name) and node.elt.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("List comprehension with dangerous function call", node.lineno))
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp):
        """检查字典推导式的键和值表达式里是否存在危险调用。"""
        # 键和值都可能藏有危险调用，因此两个位置都要单独检查。
        if isinstance(node.key, ast.Call) and isinstance(node.key.func, ast.Name) and node.key.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("Dict comprehension with dangerous function call in key", node.lineno))

        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("Dict comprehension with dangerous function call in value", node.lineno))

        # 继续递归遍历剩余子节点，例如推导式里的生成器和条件表达式。
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp):
        """检查集合推导式里是否存在危险调用。"""
        for elt in node.generators:
            if isinstance(elt, ast.comprehension):
                self.generic_visit(elt)

        if isinstance(node.elt, ast.Call) and isinstance(node.elt.func, ast.Name) and node.elt.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("Set comprehension with dangerous function call", node.lineno))

        self.generic_visit(node)

    def visit_Yield(self, node: ast.Yield):
        """检查 `yield` 产出的值里是否带有危险调用。"""
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in self.DANGEROUS_CALLS:
            self.unsafe_items.append(("Yield with dangerous function call", node.lineno))
        self.generic_visit(node)


class SecureJavaScriptAnalyzer:
    """实现 `SecureJavaScriptAnalyzer` 相关功能。"""
    DANGEROUS_PATTERNS = [
        (re.compile(r"""require\s*\(\s*['"`]child_process['"`]\s*\)"""), "Require: child_process"),
        (re.compile(r"""require\s*\(\s*['"`]fs['"`]\s*\)"""), "Require: fs"),
        (re.compile(r"""require\s*\(\s*['"`]worker_threads['"`]\s*\)"""), "Require: worker_threads"),
        (re.compile(r"""\beval\s*\("""), "Call: eval"),
        (re.compile(r"""\bFunction\s*\("""), "Call: Function"),
        (re.compile(r"""\bprocess\s*\.\s*binding\s*\("""), "Call: process.binding"),
    ]

    @classmethod
    def analyze(cls, code: str) -> List[Tuple[str, int]]:
        """处理 `analyze` 相关逻辑。"""
        issues: List[Tuple[str, int]] = []
        for pattern, description in cls.DANGEROUS_PATTERNS:
            for match in pattern.finditer(code):
                lineno = code.count("\n", 0, match.start()) + 1
                issues.append((description, lineno))
        return issues


def analyze_code_security(code: str, language: SupportLanguage) -> Tuple[bool, List[Tuple[str, int]]]:
    """
    分析待执行源码是否安全，并返回“是否安全”以及对应的问题列表。

    :param code: 待分析的源码文本。
    :param language: 源码所属的编程语言。
    :return: `(is_safe, issues)`，其中 `issues` 里的每一项都是“问题描述 + 行号”。
    """
    if language == SupportLanguage.PYTHON:
        try:
            tree = ast.parse(code)
            analyzer = SecurePythonAnalyzer()
            analyzer.visit(tree)
            return len(analyzer.unsafe_items) == 0, analyzer.unsafe_items
        except Exception as e:
            logger.error(f"[SafeCheck] Python parsing failed: {str(e)}")
            return False, [(f"Parsing Error: {str(e)}", -1)]
    if language == SupportLanguage.NODEJS:
        issues = SecureJavaScriptAnalyzer.analyze(code)
        return len(issues) == 0, issues

    logger.warning(f"[SafeCheck] Unsupported language for security analysis: {language}")
    return False, [(f"Unsupported language for security analysis: {language}", -1)]
