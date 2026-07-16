"""
【这个文件是干什么的？】
封装文本转语音模型的统一调用接口。

=====
【在项目中的角色】
它是 TTS 适配层，负责把文本、语音参数和供应商差异转换成一致的输出协议。

=====
【几个初学者需要知道的概念】
1. TTS 输出可能是音频流、字节串或远端 URL。
2. 有些 provider 还支持参考音色、情感或语速等额外参数。
3. 统一接口能让上层业务不关心底层厂商差异。

=====
【谁调用它？】
语音播报、对话语音输出以及任何需要把文本转成音频的流程都会调用它。
"""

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

import _thread as thread
import base64
import hashlib
import hmac
import json
import os
import queue
import re
import ssl
import time
from abc import ABC
from datetime import datetime
from time import mktime
from typing import Annotated, Literal
import logging
from urllib.parse import urlencode
from wsgiref.handlers import format_date_time

import httpx
import ormsgpack
import requests
import websocket
from pydantic import BaseModel, conint

from common.http_client import sync_request
from common.token_utils import num_tokens_from_string
from rag.utils.url_utils import ensure_v1


class ServeReferenceAudio(BaseModel):
    """
    做什么：
    - 对接 `ServeReferenceAudio` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    audio: bytes
    text: str


class ServeTTSRequest(BaseModel):
    """
    做什么：
    - 对接 `ServeTTSRequest` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    text: str
    chunk_length: Annotated[int, conint(ge=100, le=300, strict=True)] = 200
    # Audio format
    format: Literal["wav", "pcm", "mp3"] = "mp3"
    mp3_bitrate: Literal[64, 128, 192] = 128
    # References audios for in-context learning
    references: list[ServeReferenceAudio] = []
    # Reference id
    # For example, if you want use https://fish.audio/m/7f92f8afb8ec43bf81429cc1c9199cb1/
    # Just pass 7f92f8afb8ec43bf81429cc1c9199cb1
    reference_id: str | None = None
    # Normalize text for en & zh, this increase stability for numbers
    normalize: bool = True
    # Balance mode will reduce latency to 300ms, but may decrease stability
    latency: Literal["normal", "balanced"] = "normal"


class Base(ABC):
    """
    做什么：
    - 定义当前文件下各具体实现共享的抽象接口或公共骨架。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def __init__(self, key, model_name, base_url, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        pass

    def tts(self, audio):
        """
        做什么：
        - 为 `Base` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `audio`：参数 `audio`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        pass

    def normalize_text(self, text):
        """
        做什么：
        - 对输入数据执行 `normalize_text` 对应的整理或转换。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return re.sub(r"(\*\*|##\d+\$\$|#)", "", text)


class HTTPBasedTTS(Base):
    """
    做什么：
    - 对接 `HTTPBasedTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """

    def __init__(self, key, model_name, base_url, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        self.model_name = model_name
        self.base_url = ensure_v1(base_url)
        self.api_key = key
        self.headers = {"Content-Type": "application/json"}
        if key and key != "x":
            self.headers["Authorization"] = f"Bearer {self.api_key}"

    def _build_payload(self, text, voice, **kwargs):
        """
        做什么：
        - 构造 `_build_payload` 对应的结果结构。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return {"model": self.model_name, "voice": voice, "input": text}

    def _send_request(self, endpoint, payload, stream=True):
        """
        做什么：
        - 为 `HTTPBasedTTS` 适配器执行 `_send_request` 对应的具体模型交互逻辑。

        关键参数：
        - `endpoint`：参数 `endpoint`，供当前函数内部逻辑使用。
        - `payload`：参数 `payload`，供当前函数内部逻辑使用。
        - `stream`：参数 `stream`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        url = f"{self.base_url}{endpoint}"
        response = requests.post(
            url,
            headers=self.headers,
            json=payload,
            stream=stream,
            timeout=60,
        )

        if response.status_code != 200:
            raise Exception(f"**Error**: {response.status_code}, {response.text}")

        return response

    def _process_response(self, response):
        """
        做什么：
        - 为 `HTTPBasedTTS` 适配器执行 `_process_response` 对应的具体模型交互逻辑。

        关键参数：
        - `response`：HTTP 或 SDK 返回对象。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        for chunk in response.iter_content():
            if chunk:
                yield chunk

    def tts(self, text, voice="alloy"):
        """
        做什么：
        - 为 `HTTPBasedTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        payload = self._build_payload(text, voice)
        response = self._send_request("/audio/speech", payload)
        return self._process_response(response)


class FishAudioTTS(Base):
    """
    做什么：
    - 对接 `FishAudioTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Fish Audio"

    def __init__(self, key, model_name, base_url="https://api.fish.audio/v1/tts"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.fish.audio/v1/tts"
        key = json.loads(key)
        self.headers = {
            "api-key": key.get("fish_audio_ak"),
            "content-type": "application/msgpack",
        }
        self.ref_id = key.get("fish_audio_refid")
        self.base_url = base_url

    def tts(self, text):
        """
        做什么：
        - 为 `FishAudioTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        from http import HTTPStatus

        text = self.normalize_text(text)
        request = ServeTTSRequest(text=text, reference_id=self.ref_id)

        with httpx.Client() as client:
            try:
                with client.stream(
                    method="POST",
                    url=self.base_url,
                    content=ormsgpack.packb(request, option=ormsgpack.OPT_SERIALIZE_PYDANTIC),
                    headers=self.headers,
                    timeout=None,
                ) as response:
                    if response.status_code == HTTPStatus.OK:
                        for chunk in response.iter_bytes():
                            yield chunk
                    else:
                        response.raise_for_status()

                yield num_tokens_from_string(text)

            except httpx.HTTPStatusError as e:
                raise RuntimeError(f"**ERROR**: {e}")


class QwenTTS(Base):
    """
    做什么：
    - 对接 `QwenTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Tongyi-Qianwen"

    def __init__(self, key, model_name, base_url=""):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        import dashscope

        self.model_name = model_name
        dashscope.api_key = key

    def tts(self, text):
        """
        做什么：
        - 为 `QwenTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        from collections import deque

        from dashscope.api_entities.dashscope_response import SpeechSynthesisResponse
        from dashscope.audio.tts import ResultCallback, SpeechSynthesisResult, SpeechSynthesizer

        class Callback(ResultCallback):
            """
            做什么：
            - 对接 `Callback` 对应的模型或 provider，实现统一的 LLM 子系统接口。

            关键参数：
            - 主要构造参数请结合 `__init__` 的 docstring 阅读。
            - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

            返回：
            - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
            """
            def __init__(self) -> None:
                """
                做什么：
                - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 无显式返回值，主要完成实例初始化。
                """
                self.dque = deque()

            def _run(self):
                """
                做什么：
                - 为 `Callback` 适配器执行 `_run` 对应的具体模型交互逻辑。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                while True:
                    if not self.dque:
                        time.sleep(0)
                        continue
                    val = self.dque.popleft()
                    if val:
                        yield val
                    else:
                        break

            def on_open(self):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_open` 对应的具体模型交互逻辑。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                pass

            def on_complete(self):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_complete` 对应的具体模型交互逻辑。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                self.dque.append(None)

            def on_error(self, response: SpeechSynthesisResponse):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_error` 对应的具体模型交互逻辑。

                关键参数：
                - `response`：HTTP 或 SDK 返回对象。 类型提示为 `SpeechSynthesisResponse`。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                raise RuntimeError(str(response))

            def on_close(self):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_close` 对应的具体模型交互逻辑。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                pass

            def on_event(self, result: SpeechSynthesisResult):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_event` 对应的具体模型交互逻辑。

                关键参数：
                - `result`：参数 `result`，供当前函数内部逻辑使用。 类型提示为 `SpeechSynthesisResult`。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                if result.get_audio_frame() is not None:
                    self.dque.append(result.get_audio_frame())

        text = self.normalize_text(text)
        callback = Callback()
        SpeechSynthesizer.call(model=self.model_name, text=text, callback=callback, format="mp3")
        try:
            for data in callback._run():
                yield data
            yield num_tokens_from_string(text)

        except Exception as e:
            raise RuntimeError(f"**ERROR**: {e}")


class OpenAITTS(HTTPBasedTTS):
    """
    做什么：
    - 对接 `OpenAITTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "OpenAI"

    def __init__(self, key, model_name="tts-1", base_url="https://api.openai.com/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.openai.com/v1"
        super().__init__(key, model_name, base_url)


class SparkTTS(Base):
    """
    做什么：
    - 对接 `SparkTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "XunFei Spark"
    STATUS_FIRST_FRAME = 0
    STATUS_CONTINUE_FRAME = 1
    STATUS_LAST_FRAME = 2

    def __init__(self, key, model_name, base_url=""):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        key = json.loads(key)
        self.APPID = key.get("spark_app_id", "xxxxxxx")
        self.APISecret = key.get("spark_api_secret", "xxxxxxx")
        self.APIKey = key.get("spark_api_key", "xxxxxx")
        self.model_name = model_name
        self.CommonArgs = {"app_id": self.APPID}
        self.audio_queue = queue.Queue()

    # 用来存储音频数据

    # 生成url
    def create_url(self):
        """
        做什么：
        - 构造 `create_url` 对应的结果结构。

        关键参数：
        - 无显式业务参数；主要依赖对象状态或模块级上下文。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        url = "wss://tts-api.xfyun.cn/v2/tts"
        now = datetime.now()
        date = format_date_time(mktime(now.timetuple()))
        signature_origin = "host: " + "ws-api.xfyun.cn" + "\n"
        signature_origin += "date: " + date + "\n"
        signature_origin += "GET " + "/v2/tts " + "HTTP/1.1"
        signature_sha = hmac.new(self.APISecret.encode("utf-8"), signature_origin.encode("utf-8"), digestmod=hashlib.sha256).digest()
        signature_sha = base64.b64encode(signature_sha).decode(encoding="utf-8")
        authorization_origin = 'api_key="%s", algorithm="%s", headers="%s", signature="%s"' % (self.APIKey, "hmac-sha256", "host date request-line", signature_sha)
        authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode(encoding="utf-8")
        v = {"authorization": authorization, "date": date, "host": "ws-api.xfyun.cn"}
        url = url + "?" + urlencode(v)
        return url

    def tts(self, text):
        """
        做什么：
        - 为 `SparkTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        BusinessArgs = {"aue": "lame", "sfl": 1, "auf": "audio/L16;rate=16000", "vcn": self.model_name, "tte": "utf8"}
        Data = {"status": 2, "text": base64.b64encode(text.encode("utf-8")).decode("utf-8")}
        CommonArgs = {"app_id": self.APPID}
        audio_queue = self.audio_queue
        model_name = self.model_name

        class Callback:
            """
            做什么：
            - 对接 `Callback` 对应的模型或 provider，实现统一的 LLM 子系统接口。

            关键参数：
            - 主要构造参数请结合 `__init__` 的 docstring 阅读。
            - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

            返回：
            - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
            """
            def __init__(self):
                """
                做什么：
                - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

                关键参数：
                - 无显式业务参数；主要依赖对象状态或模块级上下文。

                返回：
                - 无显式返回值，主要完成实例初始化。
                """
                self.audio_queue = audio_queue

            def on_message(self, ws, message):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_message` 对应的具体模型交互逻辑。

                关键参数：
                - `ws`：参数 `ws`，供当前函数内部逻辑使用。
                - `message`：参数 `message`，供当前函数内部逻辑使用。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                message = json.loads(message)
                code = message["code"]
                sid = message["sid"]
                audio = message["data"]["audio"]
                audio = base64.b64decode(audio)
                status = message["data"]["status"]
                if status == 2:
                    ws.close()
                if code != 0:
                    errMsg = message["message"]
                    raise Exception(f"sid:{sid} call error:{errMsg} code:{code}")
                else:
                    self.audio_queue.put(audio)

            def on_error(self, ws, error):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_error` 对应的具体模型交互逻辑。

                关键参数：
                - `ws`：参数 `ws`，供当前函数内部逻辑使用。
                - `error`：参数 `error`，供当前函数内部逻辑使用。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                raise Exception(error)

            def on_close(self, ws, close_status_code, close_msg):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_close` 对应的具体模型交互逻辑。

                关键参数：
                - `ws`：参数 `ws`，供当前函数内部逻辑使用。
                - `close_status_code`：参数 `close_status_code`，供当前函数内部逻辑使用。
                - `close_msg`：参数 `close_msg`，供当前函数内部逻辑使用。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                self.audio_queue.put(None)  # None is terminator

            def on_open(self, ws):
                """
                做什么：
                - 为 `Callback` 适配器执行 `on_open` 对应的具体模型交互逻辑。

                关键参数：
                - `ws`：参数 `ws`，供当前函数内部逻辑使用。

                返回：
                - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                """
                def run(*args):
                    """
                    做什么：
                    - 为 `Callback` 适配器执行 `run` 对应的具体模型交互逻辑。

                    关键参数：
                    - `args`：位置参数集合。

                    返回：
                    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
                    """
                    d = {"common": CommonArgs, "business": BusinessArgs, "data": Data}
                    ws.send(json.dumps(d))

                thread.start_new_thread(run, ())

        wsUrl = self.create_url()
        websocket.enableTrace(False)
        a = Callback()
        ws = websocket.WebSocketApp(wsUrl, on_open=a.on_open, on_error=a.on_error, on_close=a.on_close, on_message=a.on_message)
        status_code = 0
        ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})
        while True:
            audio_chunk = self.audio_queue.get()
            if audio_chunk is None:
                if status_code == 0:
                    raise Exception(f"Fail to access model({model_name}) using the provided credentials. **ERROR**: Invalid APPID, API Secret, or API Key.")
                else:
                    break
            status_code = 1
            yield audio_chunk


class XinferenceTTS(HTTPBasedTTS):
    """
    做什么：
    - 对接 `XinferenceTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "Xinference"

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        base_url = kwargs.get("base_url", None)
        super().__init__(key, model_name, base_url)
        # Override headers to remove Authorization
        self.headers = {"accept": "application/json", "Content-Type": "application/json"}

    def _process_response(self, response):
        # Use chunk_size=1024 for processing response
        """
        做什么：
        - 为 `XinferenceTTS` 适配器执行 `_process_response` 对应的具体模型交互逻辑。

        关键参数：
        - `response`：HTTP 或 SDK 返回对象。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                yield chunk

    def tts(self, text, voice="中文女", stream=True):
        """
        做什么：
        - 为 `XinferenceTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `stream`：参数 `stream`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        payload = self._build_payload(text, voice)
        response = self._send_request("/v1/audio/speech", payload, stream=stream)
        return self._process_response(response)


class OllamaTTS(HTTPBasedTTS):
    """
    做什么：
    - 对接 `OllamaTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def __init__(self, key, model_name="ollama-tts", base_url="https://api.ollama.ai/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.ollama.ai/v1"
        super().__init__(key, model_name, base_url)

    def tts(self, text, voice="standard-voice"):
        """
        做什么：
        - 为 `OllamaTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        payload = self._build_payload(text, voice)
        response = self._send_request("/audio/tts", payload)
        return self._process_response(response)


class GPUStackTTS(HTTPBasedTTS):
    """
    做什么：
    - 对接 `GPUStackTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "GPUStack"

    def __init__(self, key, model_name, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        base_url = kwargs.get("base_url", None)
        super().__init__(key, model_name, base_url)
        # Add accept header
        self.headers["accept"] = "application/json"

    def _process_response(self, response):
        # Use chunk_size=1024 for processing response
        """
        做什么：
        - 为 `GPUStackTTS` 适配器执行 `_process_response` 对应的具体模型交互逻辑。

        关键参数：
        - `response`：HTTP 或 SDK 返回对象。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                yield chunk

    def tts(self, text, voice="Chinese Female", stream=True):
        """
        做什么：
        - 为 `GPUStackTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `stream`：参数 `stream`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        payload = self._build_payload(text, voice)
        response = self._send_request("/v1/audio/speech", payload, stream=stream)
        return self._process_response(response)


class SILICONFLOWTTS(HTTPBasedTTS):
    """
    做什么：
    - 对接 `SILICONFLOWTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "SILICONFLOW"

    def __init__(self, key, model_name="FunAudioLLM/CosyVoice2-0.5B", base_url="https://api.siliconflow.cn/v1"):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.siliconflow.cn/v1"
        super().__init__(key, model_name, base_url)

    def _build_payload(self, text, voice, **kwargs):
        # Custom payload structure for SILICONFLOW
        """
        做什么：
        - 构造 `_build_payload` 对应的结果结构。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        return {
            "model": self.model_name,
            "input": text,
            "voice": f"{self.model_name}:{voice}",
            "response_format": "mp3",
            "sample_rate": 123,
            "stream": True,
            "speed": 1,
            "gain": 0,
        }

    def tts(self, text, voice="anna"):
        """
        做什么：
        - 为 `SILICONFLOWTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        payload = self._build_payload(text, voice)
        response = self._send_request("/audio/speech", payload)
        return self._process_response(response)


class DeepInfraTTS(OpenAITTS):
    """
    做什么：
    - 对接 `DeepInfraTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "DeepInfra"

    def __init__(self, key, model_name, base_url="https://api.deepinfra.com/v1/openai", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.deepinfra.com/v1/openai"
        super().__init__(key, model_name, base_url, **kwargs)


class CometAPITTS(OpenAITTS):
    """
    做什么：
    - 对接 `CometAPITTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "CometAPI"

    def __init__(self, key, model_name, base_url="https://api.cometapi.com/v1", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.cometapi.com/v1"
        super().__init__(key, model_name, base_url, **kwargs)


class DeerAPITTS(OpenAITTS):
    """
    做什么：
    - 对接 `DeerAPITTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "DeerAPI"

    def __init__(self, key, model_name, base_url="https://api.deerapi.com/v1", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.deerapi.com/v1"
        super().__init__(key, model_name, base_url, **kwargs)


class FuturMixTTS(OpenAITTS):
    """
    做什么：
    - 对接 `FuturMixTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "FuturMix"

    def __init__(self, key, model_name, base_url="https://futurmix.ai/v1", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://futurmix.ai/v1"
        super().__init__(key, model_name, base_url, **kwargs)
        logging.info("[FuturMix] TTS initialized with model %s", model_name)


class StepFunTTS(OpenAITTS):
    """
    做什么：
    - 对接 `StepFunTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "StepFun"
    _SUPPORTED_RESPONSE_FORMATS = {"wav", "mp3", "flac", "opus", "pcm"}

    def __init__(self, key, model_name, base_url="https://api.stepfun.com/v1", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://api.stepfun.com/v1"
        self.default_voice = os.environ.get("STEPFUN_TTS_VOICE") or "cixingnansheng"
        super().__init__(key, model_name, base_url, **kwargs)

    def tts(self, text, voice=None, response_format: Literal["wav", "mp3", "flac", "opus", "pcm"] = "mp3"):
        """
        做什么：
        - 为 `StepFunTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `response_format`：参数 `response_format`，供当前函数内部逻辑使用。 类型提示为 `Literal['wav', 'mp3', 'flac', 'opus', 'pcm']`。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """
        text = self.normalize_text(text)
        if response_format not in self._SUPPORTED_RESPONSE_FORMATS:
            raise ValueError(f"Unsupported response_format={response_format!r}. Supported: {sorted(self._SUPPORTED_RESPONSE_FORMATS)}")

        payload = {
            "model": self.model_name,
            "voice": voice or self.default_voice,
            "input": text,
            "response_format": response_format,
        }

        response = sync_request("POST", f"{self.base_url}/audio/speech", headers=self.headers, json=payload)

        if response.status_code != 200:
            raise Exception(f"**Error**: {response.status_code}, {response.text}")

        for chunk in response.iter_bytes():
            if chunk:
                yield chunk

        yield num_tokens_from_string(text)


class RAGconTTS(Base):
    """
    做什么：
    - 对接 `RAGconTTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """

    _FACTORY_NAME = "RAGcon"

    def __init__(self, key, model_name, base_url=None, **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            base_url = "https://connect.ragcon.com/v1"

        self.base_url = ensure_v1(base_url)
        self.api_key = key
        self.model_name = model_name
        self.headers = {"accept": "application/json", "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def tts(self, text, voice="English Female", stream=True):
        """
        做什么：
        - 为 `RAGconTTS` 适配器执行 `tts` 对应的具体模型交互逻辑。

        关键参数：
        - `text`：待处理的文本内容。
        - `voice`：参数 `voice`，供当前函数内部逻辑使用。
        - `stream`：参数 `stream`，供当前函数内部逻辑使用。

        返回：
        - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
        """

        payload = {"model": self.model_name, "input": text, "voice": voice}

        response = requests.post(
            f"{self.base_url}/audio/speech",
            headers=self.headers,
            json=payload,
            stream=stream,
            timeout=60,
        )

        if response.status_code != 200:
            raise Exception(f"**Error**: {response.status_code}, {response.text}")

        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                yield chunk


class NewAPITTS(OpenAITTS):
    """
    做什么：
    - 对接 `NewAPITTS` 对应的模型或 provider，实现统一的 LLM 子系统接口。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    _FACTORY_NAME = "New API"

    def __init__(self, key, model_name, base_url="", **kwargs):
        """
        做什么：
        - 初始化对象，并保存后续执行所需的配置、依赖或默认状态。

        关键参数：
        - `key`：模型密钥或认证配置。
        - `model_name`：模型名称或 provider 侧的模型标识。
        - `base_url`：远端服务的基础地址。
        - `kwargs`：附加配置项，通常用于透传 provider 特有参数。

        返回：
        - 无显式返回值，主要完成实例初始化。
        """
        if not base_url:
            raise ValueError("url cannot be None")
        model_name = model_name.split("___")[0]
        super().__init__(key, model_name, base_url, **kwargs)
