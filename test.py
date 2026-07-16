"""
【这个文件是干什么的？】
这个文件提供一个极简 FastAPI 回显服务，用来接收请求体并原样返回。
=====
【在项目中的角色】
它在项目中更像调试或实验用入口，方便快速验证 HTTP 请求与异步处理流程。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. FastAPI 路由函数可以是异步函数；2. `Request.body()` 可以读取原始请求体；3. 直接返回字节内容时 FastAPI 会构造响应。
=====
【谁调用它？】
通常由开发者手工运行进行本地联调，或被临时实验场景调用。
"""

from fastapi import FastAPI, Request

app = FastAPI()


@app.post("/")
async def echo(request: Request):
    """
    读取请求体并原样回显，便于做最小化 HTTP 联调。
    """
    body = await request.body()
    return body


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
