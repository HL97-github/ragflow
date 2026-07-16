#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `file_utils` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`_is_zip`、`_is_pdf`、`_is_ole`、`_sha10`、`_guess_ext`、`_extract_ole10native_payload`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import io
import hashlib
import zipfile
import requests
from requests.exceptions import Timeout, RequestException
from io import BytesIO
from typing import List, Union, Tuple, Optional, Dict
import pypdf as PyPDF2
from docx import Document
import olefile


def _is_zip(h: bytes) -> bool:
    """
    概述：
        执行`_is_zip`相关逻辑。
    
    参数：
    - `h`：参数 `h`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    return h.startswith(b"PK\x03\x04") or h.startswith(b"PK\x05\x06") or h.startswith(b"PK\x07\x08")


def _is_pdf(h: bytes) -> bool:
    """
    概述：
        执行`_is_pdf`相关逻辑。
    
    参数：
    - `h`：参数 `h`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    return h.startswith(b"%PDF-")


def _is_ole(h: bytes) -> bool:
    """
    概述：
        执行`_is_ole`相关逻辑。
    
    参数：
    - `h`：参数 `h`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    return h.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")


def _sha10(b: bytes) -> str:
    """
    概述：
        执行`_sha10`相关逻辑。
    
    参数：
    - `b`：参数 `b`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    return hashlib.sha256(b).hexdigest()[:10]


def _guess_ext(b: bytes) -> str:
    """
    概述：
        执行`_guess_ext`相关逻辑。
    
    参数：
    - `b`：参数 `b`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    h = b[:8]
    if _is_zip(h):
        try:
            with zipfile.ZipFile(io.BytesIO(b), "r") as z:
                names = [n.lower() for n in z.namelist()]
                if any(n.startswith("word/") for n in names):
                    return ".docx"
                if any(n.startswith("ppt/") for n in names):
                    return ".pptx"
                if any(n.startswith("xl/") for n in names):
                    return ".xlsx"
        except Exception:
            pass
        return ".zip"
    if _is_pdf(h):
        return ".pdf"
    if _is_ole(h):
        return ".doc"
    return ".bin"


# 尝试to 提取 the real embedded 载荷 from OLE's Ole10Native。
def _extract_ole10native_payload(data: bytes) -> bytes:
    """
    概述：
        执行`_extract_ole10native_payload`相关逻辑。
    
    参数：
    - `data`：参数 `data`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """

    try:
        pos = 0
        if len(data) < 4:
            return data
        _ = int.from_bytes(data[pos : pos + 4], "little")
        pos += 4
        # 说明：这里补充实现背景、兼容性约束或调用约定。
        for _ in range(3):
            z = data.index(b"\x00", pos)
            pos = z + 1
        # 说明：跳过 unknown 4 bytes。
        pos += 4
        if pos + 4 > len(data):
            return data
        size = int.from_bytes(data[pos : pos + 4], "little")
        pos += 4
        if pos + size <= len(data):
            return data[pos : pos + size]
    except Exception:
        pass
    return data


def extract_embed_file(target: Union[bytes, bytearray]) -> List[Tuple[str, bytes]]:
    """
    概述：
        提取`extract_embed_file`相关逻辑。
    
    参数：
    - `target`：参数 `target`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    top = bytes(target)
    head = top[:8]
    out: List[Tuple[str, bytes]] = []
    seen = set()

    def push(b: bytes, name_hint: str = ""):
        """
        概述：
            执行`push`相关逻辑。
        
        参数：
        - `b`：参数 `b`，含义以当前调用链约定为准。
        - `name_hint`：参数 `name_hint`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        h10 = _sha10(b)
        if h10 in seen:
            return
        seen.add(h10)
        ext = _guess_ext(b)
        # 说明：If name_hint has an extension 使用 its basename; else 回退 to guessed ext。
        if "." in name_hint:
            fname = name_hint.split("/")[-1]
        else:
            fname = f"{h10}{ext}"
        out.append((fname, b))

    # 说明：这里补充实现背景、兼容性约束或调用约定。
    if _is_zip(head):
        try:
            with zipfile.ZipFile(io.BytesIO(top), "r") as z:
                embed_dirs = ("word/embeddings/", "word/objects/", "word/activex/", "xl/embeddings/", "ppt/embeddings/")
                for name in z.namelist():
                    low = name.lower()
                    if any(low.startswith(d) for d in embed_dirs):
                        try:
                            b = z.read(name)
                            push(b, name)
                        except Exception:
                            pass
        except Exception:
            pass
        return out

    # 说明：这里补充实现背景、兼容性约束或调用约定。
    if _is_ole(head):
        try:
            with olefile.OleFileIO(io.BytesIO(top)) as ole:
                for entry in ole.listdir():
                    p = "/".join(entry)
                    try:
                        data = ole.openstream(entry).read()
                    except Exception:
                        continue
                    if not data:
                        continue
                    if "Ole10Native" in p or "ole10native" in p.lower():
                        data = _extract_ole10native_payload(data)
                    push(data, p)
        except Exception:
            pass
        return out

    return out


def extract_links_from_docx(docx_bytes: bytes):
    """
    概述：
        提取`extract_links_from_docx`相关逻辑。
    
    参数：
    - `docx_bytes`：参数 `docx_bytes`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    links = set()
    with BytesIO(docx_bytes) as bio:
        document = Document(bio)

        # 说明：Each relationship may represent a hyperlink, 图片, footer, etc.。
        for rel in document.part.rels.values():
            if rel.reltype == ("http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"):
                links.add(rel.target_ref)

    return links


def extract_links_from_pdf(pdf_bytes: bytes):
    """
    概述：
        提取`extract_links_from_pdf`相关逻辑。
    
    参数：
    - `pdf_bytes`：参数 `pdf_bytes`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    links = set()
    with BytesIO(pdf_bytes) as bio:
        pdf = PyPDF2.PdfReader(bio)

        for page in pdf.pages:
            annots = page.get("/Annots")
            if not annots or isinstance(annots, PyPDF2.generic.IndirectObject):
                continue
            for annot in annots:
                obj = annot.get_object()
                a = obj.get("/A")
                if a and a.get("/URI"):
                    links.add(a["/URI"])

    return links


_GLOBAL_SESSION: Optional[requests.Session] = None


def _get_session(headers: Optional[Dict[str, str]] = None) -> requests.Session:
    """
    概述：
        执行`_get_session`相关逻辑。
    
    参数：
    - `headers`：参数 `headers`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    global _GLOBAL_SESSION
    if _GLOBAL_SESSION is None:
        _GLOBAL_SESSION = requests.Session()
        _GLOBAL_SESSION.headers.update({"User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0 Safari/537.36")})
    if headers:
        _GLOBAL_SESSION.headers.update(headers)
    return _GLOBAL_SESSION


def extract_html(
    url: str,
    timeout: float = 60.0,
    headers: Optional[Dict[str, str]] = None,
    max_retries: int = 2,
) -> Tuple[Optional[bytes], Dict[str, str]]:
    """
    概述：
        提取`extract_html`相关逻辑。
    
    参数：
    - `url`：参数 `url`，含义以当前调用链约定为准。
    - `timeout`：参数 `timeout`，含义以当前调用链约定为准。
    - `headers`：参数 `headers`，含义以当前调用链约定为准。
    - `max_retries`：参数 `max_retries`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    session = _get_session(headers=headers)
    metadata = {"final_url": url, "status_code": "", "content_type": "", "error": ""}

    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()

            html_bytes = resp.content
            metadata.update(
                {
                    "final_url": resp.url,
                    "status_code": str(resp.status_code),
                    "content_type": resp.headers.get("Content-Type", ""),
                }
            )
            return html_bytes, metadata

        except Timeout:
            metadata["error"] = f"Timeout after {timeout}s (attempt {attempt}/{max_retries})"
            if attempt >= max_retries:
                continue
        except RequestException as e:
            metadata["error"] = f"Request failed: {e}"
            continue

    return None, metadata
