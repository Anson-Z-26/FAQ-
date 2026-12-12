"""单进程问答入口的请求大小、频率和后台调用并发边界。"""
import asyncio
import math
import os
import threading
import time
from collections import deque

from fastapi import HTTPException
from fastapi.responses import JSONResponse


def positive_env(name, default):
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f'{name} 必须为正整数')
    return value


class QuestionBodyLimitMiddleware:
    """在 JSON 解析前限制字节数，包括未携带 Content-Length 的分块请求。"""
    def __init__(self, app, max_bytes=32768):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST' or scope['path'] not in ('/ask', '/get_answer'):
            return await self.app(scope, receive, send)

        async def reject():
            await JSONResponse({'detail': '请求内容过大，请缩短问题后重试。'}, status_code=413)(scope, receive, send)

        for key, value in scope.get('headers', []):
            if key.lower() == b'content-length':
                try:
                    if int(value) > self.max_bytes:
                        return await reject()
                except ValueError:
                    return await JSONResponse({'detail': '请求长度无效。'}, status_code=400)(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            chunk = message.get('body', b'')
            size += len(chunk)
            if size > self.max_bytes:
                return await reject()
            chunks.append(chunk)
            if not message.get('more_body', False):
                break
        body, delivered = b''.join(chunks), False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return await receive()
        return await self.app(scope, replay, send)


class QuestionRequestGuard:
    def __init__(self, *, requests_per_window=20, window_seconds=60, max_concurrent=4,
                 max_clients=10000, clock=time.monotonic):
        if min(requests_per_window, window_seconds, max_concurrent, max_clients) < 1:
            raise ValueError('问答限流参数必须为正数')
        self.limit = requests_per_window
        self.window = window_seconds
        self.max_concurrent = max_concurrent
        self.max_clients = max_clients
        self.clock = clock
        self.clients = {}
        self.active = 0
        self.tasks = set()
        self.next_cleanup = 0
        self.lock = threading.Lock()

    @classmethod
    def from_env(cls):
        return cls(requests_per_window=positive_env('QA_RATE_LIMIT', 20),
                   window_seconds=positive_env('QA_RATE_WINDOW_SECONDS', 60),
                   max_concurrent=positive_env('QA_MAX_CONCURRENT', 4))

    def acquire(self, ip):
        with self.lock:
            now = self.clock()
            cutoff = now-self.window
            if now >= self.next_cleanup:
                self.clients = {key: rows for key, rows in self.clients.items() if rows[-1] > cutoff}
                self.next_cleanup = now+min(self.window, 30)
            rows = self.clients.get(ip)
            if rows is not None:
                while rows and rows[0] <= cutoff:
                    rows.popleft()
                if not rows:
                    del self.clients[ip]
                    rows = None
            if rows is not None and len(rows) >= self.limit:
                raise HTTPException(429, '提问有些频繁，请稍后重试。',
                                    headers={'Retry-After': str(max(1, math.ceil(rows[0]+self.window-now)))})
            if rows is None and len(self.clients) >= self.max_clients:
                raise HTTPException(503, '服务繁忙，请稍后重试。', headers={'Retry-After': '30'})
            if self.active >= self.max_concurrent:
                raise HTTPException(503, '回答服务正在处理较多请求，请稍后重试。', headers={'Retry-After': '1'})
            if rows is None:
                rows = self.clients[ip] = deque()
            rows.append(now)
            self.active += 1

    def finish(self, task):
        with self.lock:
            self.active -= 1
            self.tasks.discard(task)
        # 请求取消后后台任务仍运行；取走异常，避免未处理任务异常日志。
        if not task.cancelled():
            task.exception()

    async def run(self, ip, function, *args, **kwargs):
        self.acquire(ip)
        try:
            task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        except BaseException:
            with self.lock:
                self.active -= 1
            raise
        # shield 的调用方取消后仍持有任务，直到完成回调回收。
        self.tasks.add(task)
        task.add_done_callback(self.finish)
        # 取消 HTTP 等待不会释放仍在执行模型请求的槽位。
        return await asyncio.shield(task)


def question_guard(req):
    guard = getattr(req.app.state, 'question_guard', None)
    if guard is None:
        guard = req.app.state.question_guard = QuestionRequestGuard.from_env()
    return guard


async def run_question(req, function, *args, **kwargs):
    # 代理头仅由 uvicorn 的受信任代理设置处理，此处不读取客户端自报的 X-Forwarded-For。
    ip = req.client.host if req.client else 'unknown'
    return await question_guard(req).run(ip, function, *args, **kwargs)
