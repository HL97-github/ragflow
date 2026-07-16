"""
模块说明：
    封装聊天基准测试所需的会话创建、查询与流式调用逻辑。

核心对象：
    包含聊天异常、会话管理、模型解析和流式响应采样。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

import json
import time
from typing import Any, Dict, List, Optional

from .http_client import HttpClient
from .metrics import ChatSample


class ChatError(RuntimeError):
    """表示聊天基准流程中的错误。"""
    pass


def delete_chat(client: HttpClient, chat_id: str) -> None:
    """删除基准测试过程中创建的对话助手。"""
    payload = {"ids": [chat_id]}
    res = client.request_json("DELETE", "/chats", json_body=payload)
    if res.get("code") != 0:
        raise ChatError(f"Delete chat failed: {res.get('message')}")


def create_chat(
    client: HttpClient,
    name: str,
    dataset_ids: Optional[List[str]] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """创建聊天基准要使用的对话助手。"""
    body = dict(payload or {})
    if "name" not in body:
        body["name"] = name
    if dataset_ids is not None and "kb_ids" not in body:
        body["kb_ids"] = dataset_ids
    res = client.request_json("POST", "/chats", json_body=body)
    if res.get("code") != 0:
        raise ChatError(f"Create chat failed: {res.get('message')}")
    return res.get("data", {})


def get_chat(client: HttpClient, chat_id: str) -> Dict[str, Any]:
    """查询指定对话助手的完整配置。"""
    res = client.request_json("GET", f"/chats/{chat_id}")
    if res.get("code") != 0:
        raise ChatError(f"Get chat failed: {res.get('message')}")
    data = res.get("data", {})
    if not data:
        raise ChatError("Chat not found")
    return data


def resolve_model(model: Optional[str], chat_data: Optional[Dict[str, Any]]) -> str:
    """优先使用传入参数，否则从对话配置中解析模型标识。"""
    if model:
        return model
    if chat_data:
        llm_id = chat_data.get("llm_id")
        if llm_id:
            return llm_id
    raise ChatError("Model name is required; provide --model or use a chat with llm_id.")


def _parse_stream_error(response) -> Optional[str]:
    """在流式响应启动前检查接口是否已经返回错误载荷。"""
    content_type = response.headers.get("Content-Type", "")
    if "text/event-stream" in content_type:
        return None
    try:
        payload = response.json()
    except Exception:
        return f"Unexpected non-stream response (status {response.status_code})"
    if payload.get("code") not in (0, None):
        return payload.get("message", "Unknown error")
    return f"Unexpected non-stream response (status {response.status_code})"


def stream_chat_completion(
    client: HttpClient,
    chat_id: str,
    model: str,
    messages: List[Dict[str, Any]],
    extra_body: Optional[Dict[str, Any]] = None,
) -> ChatSample:
    """调用流式聊天接口并记录首包与总耗时。"""
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if extra_body:
        payload["extra_body"] = extra_body
    t0 = time.perf_counter()
    response = client.request(
        "POST",
        f"/openai/{chat_id}/chat/completions",
        json_body=payload,
        stream=True,
    )
    error = _parse_stream_error(response)
    if error:
        response.close()
        return ChatSample(t0=t0, t1=None, t2=None, error=error)

    t1: Optional[float] = None
    t2: Optional[float] = None
    stream_error: Optional[str] = None
    content_parts: List[str] = []
    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                t2 = time.perf_counter()
                break
            try:
                chunk = json.loads(data)
            except Exception as exc:
                stream_error = f"Invalid JSON chunk: {exc}"
                t2 = time.perf_counter()
                break
            choices = chunk.get("choices") or []
            choice = choices[0] if choices else {}
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if t1 is None and isinstance(content, str) and content != "":
                t1 = time.perf_counter()
            if isinstance(content, str) and content:
                content_parts.append(content)
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                t2 = time.perf_counter()
                break
    finally:
        response.close()

    if t2 is None:
        t2 = time.perf_counter()
    response_text = "".join(content_parts) if content_parts else None
    if stream_error:
        return ChatSample(t0=t0, t1=t1, t2=t2, error=stream_error, response_text=response_text)
    if t1 is None:
        return ChatSample(t0=t0, t1=None, t2=t2, error="No assistant content received", response_text=response_text)
    return ChatSample(t0=t0, t1=t1, t2=t2, error=None, response_text=response_text)
