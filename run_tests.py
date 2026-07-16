#!/usr/bin/env python3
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

"""
【这个文件是干什么的？】
这个文件实现一个本地测试运行器，用命令行参数包装 `pytest`，统一测试目录、覆盖率、并行和筛选选项。
=====
【在项目中的角色】
它在项目中承担测试入口脚本的角色，帮助开发者用一致方式执行单元测试。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. 最终还是在调用 `pytest`；2. 这里负责把命令行选项组装成 pytest 参数；3. 颜色输出只是为了增强终端可读性。
=====
【谁调用它？】
通常由开发者直接在命令行执行，也可被本地脚本或 CI 步骤调用。
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path
from typing import List
import platform
from enum import Enum
class Colors(Enum):
    """
    定义终端彩色输出用到的 ANSI 颜色枚举。
    """

    RED = "\033[0;31m"
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE = "\033[0;34m"
    BLACK = '\033[30m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    NC = "\033[0m"  # No Color

def _is_color_supported() -> bool:
    """
    检测当前终端环境是否支持彩色输出。
    """
     # 非交互式终端通常不支持彩色输出。
    if not sys.stdout.isatty():
        return False
    
    # 处理 Windows 平台。
    if sys.platform.startswith("win"):
        try:
            # 获取 Windows 版本号。
            win_version = platform.version()
            major, _, build = map(int, win_version.split("."))
            if not (major >= 10 and build >= 10586):
                return False
            from ctypes import windll
            # 主动为 Windows 终端开启 ANSI 支持。
            INVALID_HANDLE_VALUE = -1
            kernel32 = windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE       
            if handle == INVALID_HANDLE_VALUE:
                return False
            success = kernel32.SetConsoleMode(handle, 7)
            return bool(success)
        except BaseException as e:
            if isinstance(e, (SystemExit, KeyboardInterrupt)):
                raise e
            return False
    # 处理 Linux 或 macOS 平台。
    else:
        try:
            # 检测终端支持的颜色数量。
            result = subprocess.check_output(
                ["tput", "colors"], 
                stderr=subprocess.DEVNULL,
                text=True
            )
            color_count = int(result.strip())
            return color_count >= 8
        # 显式捕获与 `tput` 相关的异常。
        except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
            return False 
        
COLOR_SUPPORT = _is_color_supported()

def set_color(s: str,
              color: str) -> str:
    """
    按给定颜色为文本包裹 ANSI 转义码。
    """
    
    if COLOR_SUPPORT:
        return f"{getattr(Colors, color.strip().upper()).value}{s}{Colors.NC.value}"
    return f"{s}"  # pragma: no cover

class TestRunner:
    """
    封装本地单元测试运行流程。
    """

    def __init__(self):
        """
        初始化项目路径、测试目录和命令行选项默认值。
        """
        self.project_root = Path(__file__).parent.resolve()
        self.ut_dir = Path(self.project_root / "test" / "unit_test")
        # 默认运行选项。
        self.coverage = False
        self.parallel = False
        self.verbose = False
        self.ignore_syntax_warning = False
        self.markers = ""
        self.test_path = ""
        self.keyword = ""

        # 当前使用的 Python 解释器路径。
        self.python = sys.executable

    @staticmethod
    def print_info(message: str) -> None:
        """
        输出带信息级别前缀的提示文本。
        """
        print(f"{set_color(s="[INFO]",color="blue")} {message}")

    @staticmethod
    def print_error(message: str) -> None:
        """
        输出带错误级别前缀的提示文本。
        """
        print(f"{set_color(s="[ERROR]",color="red")} {message}")

    @staticmethod
    def show_usage() -> None:
        """
        打印脚本的使用说明。
        """
        usage = """
RAGFlow Unit Test Runner
Usage: python run_tests.py [OPTIONS]

OPTIONS:
    -h, --help              Show this help message
    -c, --coverage          Run tests with coverage report
    -p, --parallel          Run tests in parallel (requires pytest-xdist)
    -i, --ignore            Run tests with "-W ignore::SyntaxWarning" option
    -v, --verbose           Verbose output
    -t, --test FILE         Run specific test file or directory
    -m, --markers MARKERS   Run tests with specific markers (e.g., "unit", "integration")

EXAMPLES:
    # Run all tests
    python run_tests.py

    # Run with coverage
    python run_tests.py --coverage

    # Run in parallel
    python run_tests.py --parallel

    # 再执行测试。 with "-W ignore::SyntaxWarning" option
    python run_tests.py --ignore

    # Run specific test file
    python run_tests.py --test services/test_dialog_service.py

    # Run only unit tests
    python run_tests.py --markers "unit"

    # 再执行测试。 with coverage and parallel execution
    python run_tests.py --coverage --parallel

"""
        print(usage)

    def build_pytest_command(self) -> List[str]:
        """
        根据当前配置组装 pytest 命令参数。
        """
        cmd = ["pytest"]
        if self.test_path:
            test_target = Path(self.test_path)
            if not test_target.is_absolute():
                test_target = self.project_root / test_target
            cmd.append(str(test_target))
        else:
            cmd.append(str(self.ut_dir))

        # 追加 marker 过滤参数。
        if self.markers:
            cmd.extend(["-m", self.markers])
        if self.keyword:
            cmd.extend(["-k", self.keyword])

        # 追加详细输出参数。
        if self.verbose:
            cmd.extend(["-vv"])
        else:
            cmd.append("-v")

        # 追加覆盖率参数。
        if self.coverage:
            # 这里传入的是相对测试目录的源码路径。
            source_path = str(self.project_root / "common")
            cmd.extend(["--cov", source_path, "--cov-report", "html", "--cov-report", "term"])

        # 追加并行执行参数。
        if self.parallel:
            # 尝试获取 CPU 核心数。
            try:
                import multiprocessing

                cpu_count = multiprocessing.cpu_count()
                cmd.extend(["-n", str(cpu_count)])
            except ImportError:
                # 如果拿不到 multiprocessing，就回退到 pytest-xdist 的 auto 模式。
                cmd.extend(["-n", "auto"])

        # 追加忽略语法告警参数。
        if self.ignore_syntax_warning:
            cmd.extend(["-W", "ignore::SyntaxWarning"])

        # 如果存在 `pyproject.toml`，就追加其中的默认配置。
        pyproject_path = self.project_root / "pyproject.toml"
        if pyproject_path.exists():
            cmd.extend(["--config-file", str(pyproject_path)])

        return cmd

    def run_tests(self) -> bool:
        """
        执行最终组装出的 pytest 命令。
        """
        # 切换到项目根目录执行测试。
        os.chdir(self.project_root)

        # 组装最终执行命令。
        cmd = self.build_pytest_command()

        # 打印本次测试配置。
        self.print_info("Running RAGFlow Unit Tests")
        self.print_info("=" * 40)
        self.print_info(f"Test Directory: {self.ut_dir}")
        self.print_info(f"Coverage: {self.coverage}")
        self.print_info(f"Parallel: {self.parallel}")
        self.print_info(f"Verbose: {self.verbose}")
        if self.test_path:
            self.print_info(f"Test target: {self.test_path}")

        if self.markers:
            self.print_info(f"Markers: {self.markers}")
        if self.keyword:
            self.print_info(f"Keyword: {self.keyword}")

        print(f"\n{set_color(s="[EXECUTING]",color='blue')} {' '.join(cmd)}\n")

        # 执行 pytest。
        try:
            result = subprocess.run(cmd, check=False)

            if result.returncode == 0:
                print(f"\n{set_color(s="[SUCCESS]",color="green")} All tests passed!")

                if self.coverage:
                    coverage_dir = self.ut_dir / "htmlcov"
                    if coverage_dir.exists():
                        index_file = coverage_dir / "index.html"
                        print(f"\n{set_color(s="[INFO]",color="blue")} Coverage report generated:")
                        print(f"    {index_file}")
                        print("\nOpen with:")
                        print(f"    - Windows: start {index_file}")
                        print(f"    - macOS: open {index_file}")
                        print(f"    - Linux: xdg-open {index_file}")

                return True
            else:
                print(f"\n{set_color(s="[FAILURE]",color="red")} Some tests failed!")
                return False

        except KeyboardInterrupt:
            print(f"\n{set_color(s="[INTERRUPTED]",color="yellow")} Test execution interrupted by user")
            return False
        except Exception as e:
            self.print_error(f"Failed to execute tests: {e}")
            return False

    def parse_arguments(self) -> bool:
        """
        解析命令行参数并写回运行器配置。
        """
        parser = argparse.ArgumentParser(
            description="RAGFlow Unit Test Runner",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  python run_tests.py                    # Run all tests
  python run_tests.py --coverage         # Run with coverage
  python run_tests.py --parallel         # Run in parallel
  python run_tests.py --test services/test_dialog_service.py  # Run specific test
  python run_tests.py --markers "unit"   # Run only unit tests
  python run_tests.py --ignore           # Run with "-W ignore::SyntaxWarning" option
""",
        )

        parser.add_argument("-c", "--coverage", action="store_true", help="Run tests with coverage report")

        parser.add_argument("-p", "--parallel", action="store_true", help="Run tests in parallel (requires pytest-xdist)")

        parser.add_argument("-i", "--ignore", action="store_true", help="Run tests with '-W ignore::SyntaxWarning' ")

        parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

        parser.add_argument("-t", "--test", type=str, default="", help="Run specific test file or directory")

        parser.add_argument("-k", "--keyword", type=str, default="", help="Run tests matching keyword expression (pytest -k)")

        parser.add_argument("-m", "--markers", type=str, default="", help="Run tests with specific markers (e.g., 'unit', 'integration')")

        try:
            args = parser.parse_args()

            # 把解析出的参数写回运行器配置。
            self.coverage = args.coverage
            self.parallel = args.parallel
            self.verbose = args.verbose
            self.markers = args.markers
            self.ignore_syntax_warning = args.ignore
            self.test_path = args.test
            self.keyword = args.keyword

            return True

        except SystemExit:
            # `argparse` 已经输出帮助信息，这里直接退出。
            return False
        except Exception as e:
            self.print_error(f"Error parsing arguments: {e}")
            return False

    def run(self) -> int:
        """
        串起参数解析与测试执行的主流程。
        """
        # 先解析命令行参数。
        if not self.parse_arguments():
            return 1

        # 再执行测试。
        success = self.run_tests()

        return 0 if success else 1


def main():
    """
    作为脚本入口创建运行器并开始执行。
    """
    runner = TestRunner()
    return runner.run()


if __name__ == "__main__":
    sys.exit(main())
