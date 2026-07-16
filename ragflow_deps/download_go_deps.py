#!/usr/bin/env python3

# PEP 723 脚本元数据
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "nltk",
#   "huggingface-hub"
# ]
# ///

# 这个脚本会下载 `infiniflow/ragflow_deps` Docker 镜像中预烘焙的全部产物。
# 你可以在任意目录执行它，因为 `__main__` 会先切换到当前文件所在目录，
# 所有输出都会落在 `ragflow_deps/` 下，而不受调用时工作目录影响。
#
# 与构建上下文的关系：`ragflow_deps/Dockerfile` 是以 `ragflow_deps/` 作为构建上下文构建的，
# 所以这里写出的文件必须直接落在 `ragflow_deps/` 顶层。Dockerfile 里的 COPY 语句默认这些
# 顶层路径存在，例如 `huggingface.co`、`nltk_data`、`cl100k_base.tiktoken`、
# `*.deb`、`*.jar`、`*.tar.gz`、`stagehand-server-v3-linux-<arch>`。
#
# 典型流程：
#
#   uv run python3 ragflow_deps/download_deps.py            # 下载依赖
#   cd ragflow_deps
#   docker build -f Dockerfile -t infiniflow/ragflow_deps .
#
# 主仓库根目录下构建的 `Dockerfile` 会通过
# `--mount=type=bind,from=infiniflow/ragflow_deps:latest,...` 使用这个镜像，
# 因此本地这些文件的摆放位置不会影响主镜像的构建逻辑。

"""
【这个文件是干什么的？】
这个文件用于下载 Go 构建路径依赖的浏览器服务和原生静态库资源。
=====
【在项目中的角色】
它在项目中承担 Go 相关依赖准备脚本的角色，让 `build.sh` 在离线或 CI 场景下也能找到所需本地文件。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. 这里重点下载 stagehand 与原生静态库；2. 脚本会展示下载进度；3. 下载后还会把压缩包解压到约定目录。
=====
【谁调用它？】
通常由开发者在准备 Go 构建环境时手工执行。
"""

import argparse
import os
import sys
import requests
from typing import Union


def get_urls(use_china_mirrors=False) -> list[Union[str, list[str]]]:
    """
    根据是否使用国内镜像返回 Go 构建所需依赖的下载地址列表。
    """
    if use_china_mirrors:
        return [
            # stagehand-server-v3 的 Node.js SEA 二进制文件，供本地模式下的 Browser 组件使用。
            #
            # go.mod 里固定的 stagehand-go 模块版本与这里下载的 stagehand-server 二进制
            # 只是“宽松匹配”的关系：两者都保持在 v3.x 主线，就视为协议兼容。
            # 它们的具体版本号并不会一一对应，例如当前 Go SDK 是 v3.21.0，
            # 而这里使用的 server 发行版是 v3.7.2。
            #
            # 每次 go.mod 升级时，都应该把这里的 URL 刷新为当前最新的 server 发行版。
            # 不需要维护逐版本对应关系，“都在 v3.x 上”就是这里的兼容契约。
            "https://gh-proxy.com/https://github.com/browserbase/stagehand/releases/download/stagehand-server-v3/v3.7.2/stagehand-server-v3-linux-x64",
            "https://gh-proxy.com/https://github.com/browserbase/stagehand/releases/download/stagehand-server-v3/v3.7.2/stagehand-server-v3-linux-arm64",
            # Go 构建需要的原生静态库（pdfium、pdf_oxide、office_oxide）。
            # 这些文件会被 `build.sh` 中的 `check_*_deps` 逻辑使用，提前下载可以避免 CI 再走网络。
            ["https://gh-proxy.com/https://github.com/kognitos/pdfium-static/releases/download/chromium%2F7809/pdfium-linux-x64-static.tgz", "pdfium-linux-x64-static.tgz"],
            ["https://gh-proxy.com/https://github.com/yfedoseev/pdf_oxide/releases/download/v0.3.73/pdf_oxide-go-ffi-linux-amd64.tar.gz", "pdf_oxide-go-ffi-linux-amd64.tar.gz"],
            ["https://gh-proxy.com/https://github.com/yfedoseev/office_oxide/releases/download/v0.1.3/native-linux-x86_64.tar.gz", "office_oxide-linux-x86_64.tar.gz"],
        ]
    else:
        return [
            # stagehand-server-v3 的 Node.js SEA 二进制文件，供本地模式下的 Browser 组件使用。
            #
            # go.mod 里固定的 stagehand-go 模块版本与这里下载的 stagehand-server 二进制
            # 只是“宽松匹配”的关系：两者都保持在 v3.x 主线，就视为协议兼容。
            # 它们的具体版本号并不会一一对应，例如当前 Go SDK 是 v3.21.0，
            # 而这里使用的 server 发行版是 v3.7.2。
            #
            # 每次 go.mod 升级时，都应该把这里的 URL 刷新为当前最新的 server 发行版。
            # 不需要维护逐版本对应关系，“都在 v3.x 上”就是这里的兼容契约。
            "https://github.com/browserbase/stagehand/releases/download/stagehand-server-v3/v3.7.2/stagehand-server-v3-linux-x64",
            "https://github.com/browserbase/stagehand/releases/download/stagehand-server-v3/v3.7.2/stagehand-server-v3-linux-arm64",
            # Go 构建需要的原生静态库（pdfium、pdf_oxide、office_oxide）。
            # 这些文件会被 `build.sh` 中的 `check_*_deps` 逻辑使用，提前下载可以避免 CI 再走网络。
            ["https://github.com/kognitos/pdfium-static/releases/download/chromium%2F7809/pdfium-linux-x64-static.tgz", "pdfium-linux-x64-static.tgz"],
            ["https://github.com/yfedoseev/pdf_oxide/releases/download/v0.3.73/pdf_oxide-go-ffi-linux-amd64.tar.gz", "pdf_oxide-go-ffi-linux-amd64.tar.gz"],
            ["https://github.com/yfedoseev/office_oxide/releases/download/v0.1.3/native-linux-x86_64.tar.gz", "office_oxide-linux-x86_64.tar.gz"],
        ]


def download_with_progress(url, filename):
    """
    下载指定 URL 到本地文件，并在终端输出进度。
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024

    with open(filename, "wb") as file:
        downloaded = 0
        for data in response.iter_content(block_size):
            file.write(data)
            downloaded += len(data)

            if total_size > 0:
                progress = (downloaded / total_size) * 100
                sys.stdout.write(f"\rProgress: {progress:.1f}% ({downloaded}/{total_size} bytes)")
                sys.stdout.flush()

    print()


if __name__ == "__main__":
    # 把当前工作目录固定到本文件所在目录，这样无论用户从哪里执行脚本，
    # 相对输出路径（如 `huggingface.co/`、`nltk_data/`、`*.deb`、`*.jar`、`*.tar.gz` 等）
    # 都会落到 `ragflow_deps/` 顶层。这里正是 `ragflow_deps/Dockerfile` 的构建上下文。
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(description="Download dependencies with optional China mirror support")
    parser.add_argument("--china-mirrors", action="store_true", help="Use China-accessible mirrors for downloads")
    args = parser.parse_args()

    urls = get_urls(args.china_mirrors)

    # 某些镜像站会拒绝默认 User-Agent，但这里保留原注释代码，仅在需要时可恢复设置。
    #     opener = urllib.request.build_opener()
    #     opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    #     urllib.request.install_opener(opener)

    for url in urls:
        download_url = url[0] if isinstance(url, list) else url
        filename = url[1] if isinstance(url, list) else url.split("/")[-1]
        print(f"Downloading {filename} from {download_url}...")
        if not os.path.exists(filename):
            download_with_progress(download_url, filename)

    # 把原生静态库解压到 `~/ragflow-native-libs`，供 Go 构建使用。
    # 这样 `build.sh` 在没有网络时也能找到本地依赖。
    native_deps_dir = os.path.expanduser("~/ragflow-native-libs")
    extractions = [
        ("pdfium-linux-x64-static.tgz", "pdfium-static"),
        ("pdf_oxide-go-ffi-linux-amd64.tar.gz", "pdf_oxide"),
        ("office_oxide-linux-x86_64.tar.gz", "office_oxide"),
    ]
    import tarfile

    for archive, subdir in extractions:
        archive_path = os.path.join(os.getcwd(), archive)
        if not os.path.isfile(archive_path):
            print(f"  Skipping extraction: {archive} not found")
            continue
        target = os.path.join(native_deps_dir, subdir)
        if os.path.isdir(target):
            print(f"  ✓ {subdir} already extracted to {target}")
            continue
        os.makedirs(target, exist_ok=True)
        print(f"  Extracting {archive} → {target}")
        with tarfile.open(archive_path) as tf:
            tf.extractall(target)
