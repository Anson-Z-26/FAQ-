"""校园课表 HTTP 边界。电脑端和手机端共用，课表登录与问答会话完全分离。"""
import asyncio
import json
import os
import sqlite3
import threading
import time
from collections import defaultdict, deque
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from service.ehall import CampusError, browser_fingerprint

router = APIRouter(prefix='/campus', tags=['校园课表'])
COOKIE = 'campus_session'


class BrowserContext(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    browser: str = Field(max_length=60)
    engine: str = Field(max_length=60)
    os: str = Field(max_length=60)
    cpu: str = Field(max_length=30)
    device_type: str = Field(max_length=30)
    device_model: str = Field(max_length=80)
    device_vendor: str = Field(max_length=60)
    platform: str = Field(max_length=60)
    language: str = Field(max_length=30)
    hardware_concurrency: int = Field(ge=0, le=1024)
    max_touch_points: int = Field(ge=0, le=100)
    device_memory: float = Field(ge=0, le=1024)
    canvas_png: str = Field(min_length=1, max_length=30000)


class SessionBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    browser_context: BrowserContext | None = None


class LoginBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    student_id: str = Field(min_length=1, max_length=40, pattern=r'^[A-Za-z0-9]+$')
    password: SecretStr = Field(min_length=1, max_length=32)


class ReauthBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    value: SecretStr = Field(default=SecretStr(''), max_length=32)
    acknowledged: bool = Field(default=False, strict=True)


class EmptyBody(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Track(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    a: float = Field(ge=-300, le=300)
    b: float = Field(ge=-1000, le=1000)
    c: float = Field(ge=0, le=120000)


class CaptchaBody(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    canvas_length: int = Field(ge=280, le=280)
    move_length: float = Field(ge=0, le=240)
    tracks: list[Track] = Field(min_length=3, max_length=300)


class RateLimit:
    def __init__(self):
        self.entries = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key, limit=20):
        now = time.monotonic()
        with self.lock:
            for old in list(self.entries):
                if not self.entries[old] or self.entries[old][-1] < now - 300:
                    del self.entries[old]
            if key not in self.entries and len(self.entries) >= 2048:
                raise CampusError('rate_limited', '请求较多，请稍后重试。', 429)
            attempts = self.entries[key]
            while attempts and attempts[0] < now - 300:
                attempts.popleft()
            if len(attempts) >= limit:
                raise CampusError('rate_limited', '操作过于频繁，请稍后重试，避免学校账号被锁定。', 429)
            attempts.append(now)


rate_limit = RateLimit()


def reply(data, status=200):
    return JSONResponse(data, status_code=status, headers={'Cache-Control': 'no-store',
                                                         'X-Content-Type-Options': 'nosniff'})


def origin_guard(req):
    # 自定义请求头阻止跨站表单登录；不开放 CORS。公网 HTTP 需要显式开启。
    if req.headers.get('X-Campus-Client') != 'mobile-web':
        raise CampusError('invalid_origin', '请从课表入口发起请求。', 403)
    if req.headers.get('sec-fetch-site') == 'cross-site':
        raise CampusError('invalid_origin', '不允许跨站访问课表服务。', 403)
    origin = req.headers.get('origin')
    if origin:
        p = urlsplit(origin)
        if (p.scheme, p.netloc) != (req.url.scheme, req.url.netloc):
            raise CampusError('invalid_origin', '课表请求来源不一致，请刷新页面。', 403)
    allow_http = os.getenv('CAMPUS_ALLOW_HTTP', '').lower() in ('true', '1', 'yes')
    if not allow_http and req.url.scheme != 'https' and req.url.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise CampusError('https_required', '连接学校账号需要通过 HTTPS 访问本项目。', 426)


async def body(req, model, allow_empty=False):
    # FastAPI 默认校验错误可能回显 input；登录密码一律不进入错误响应。
    raw = bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw) > 65536:
            raise CampusError('invalid_input', '提交内容过大。', 413)
    try:
        return model.model_validate({} if not raw and allow_empty else json.loads(raw))
    except (ValueError, ValidationError, UnicodeDecodeError):
        raise CampusError('invalid_input', '提交内容格式不正确，请检查后重试。', 400) from None
    finally:
        raw.clear()


def client_for(req):
    client = req.app.state.campus_sessions.get(req.cookies.get(COOKIE, ''))
    if not client:
        raise CampusError('session_expired', '课表会话已过期，请重新打开课表入口。', 401)
    return client


async def execute(req, action, limited=False):
    permitted = False
    try:
        origin_guard(req)
        permitted = True
        if limited:
            rate_limit.check(('ip', req.client.host if req.client else 'unknown'))
            if req.cookies.get(COOKIE):
                rate_limit.check(('session', req.cookies[COOKIE]), limit=12)
        response = await action()
    except CampusError as exc:
        response = reply({'code': exc.code, 'message': str(exc)}, exc.status)
    store = req.app.state.campus_sessions
    if permitted and hasattr(store, 'checkpoint'):
        sid = req.cookies.get(COOKIE, '')
        # 新建会话的 Cookie 由 /session 设置；已有会话每次操作后保存最新学校 Cookie。
        try:
            await asyncio.to_thread(store.checkpoint, sid)
        except (sqlite3.Error, OSError, ValueError):
            return reply({'code': 'session_storage_failed', 'message': '暂时无法加密保存学校连接，请稍后重新打开课表入口。'}, 503)
        remaining = store.remaining(sid)
        if remaining:
            response.set_cookie(COOKIE, sid, max_age=remaining, httponly=True,
                                secure=req.url.scheme == 'https', samesite='strict', path='/campus')
    return response


async def call(client, method, *args):
    def run():
        with client.lock:
            return getattr(client, method)(*args)
    return await asyncio.to_thread(run)


@router.get('/status')
async def status(req: Request):
    async def run():
        client = req.app.state.campus_sessions.get(req.cookies.get(COOKIE, ''))
        store = req.app.state.campus_sessions
        return reply({**(await call(client, 'resume') if client else {'authenticated': False}),
                      'expires_in': store.remaining(req.cookies.get(COOKIE, '')) if hasattr(store, 'remaining') else store.ttl,
                      'source': '西安电子科技大学网上办事大厅'})
    return await execute(req, run)


@router.post('/session')
async def session(req: Request):
    async def run():
        store = req.app.state.campus_sessions
        old = store.get(req.cookies.get(COOKIE, ''))
        if old:
            return reply(await call(old, 'resume'))
        payload = await body(req, SessionBody, allow_empty=True)
        fingerprint = browser_fingerprint(payload.browser_context.model_dump()) if payload.browser_context else ''
        sid = store.create()
        client = store.get(sid)
        client.configure_browser(fingerprint, req.headers.get('user-agent', ''))
        if payload.browser_context:
            try:
                # 在用户填写密码前完成学校页面与设备初始化，避免无效提交。
                await call(client, 'prepare')
            except Exception:
                await asyncio.to_thread(store.drop, sid)
                raise
        response = reply(await call(client, 'connection_state'))
        response.set_cookie(COOKIE, sid, max_age=store.remaining(sid) if hasattr(store, 'remaining') else store.ttl, httponly=True,
                            secure=req.url.scheme == 'https', samesite='strict', path='/campus')
        return response
    return await execute(req, run, limited=True)


@router.post('/login')
async def login(req: Request):
    async def run():
        payload = await body(req, LoginBody)
        result = await call(client_for(req), 'login', payload.student_id, payload.password.get_secret_value())
        return reply(result)
    return await execute(req, run, limited=True)


@router.get('/captcha')
async def captcha(req: Request):
    async def run():
        return reply(await call(client_for(req), 'captcha'))
    return await execute(req, run, limited=True)


@router.post('/reauth/send-code')
async def send_reauth_code(req: Request):
    async def run():
        # 不接收收件地址或核验方式，均由学校当前会话决定。
        await body(req, EmptyBody, allow_empty=True)
        return reply(await call(client_for(req), 'send_reauth_code'))
    return await execute(req, run, limited=True)


@router.post('/reauth/verify')
async def verify_reauth(req: Request):
    async def run():
        payload = await body(req, ReauthBody)
        return reply(await call(client_for(req), 'verify_reauth', payload.value.get_secret_value(), payload.acknowledged))
    return await execute(req, run, limited=True)


@router.post('/captcha/verify')
async def verify(req: Request):
    async def run():
        payload = await body(req, CaptchaBody)
        result = await call(client_for(req), 'verify_captcha', payload.canvas_length,
                            payload.move_length, [x.model_dump() for x in payload.tracks])
        return reply(result)
    return await execute(req, run, limited=True)


@router.get('/schedule')
async def schedule(req: Request):
    async def run():
        if set(req.query_params)-{'refresh'} or req.query_params.get('refresh', '') not in ('', '1'):
            raise CampusError('invalid_input', '课表自动读取学校当前学期，请从课表入口刷新。', 400)
        return reply(await call(client_for(req), 'schedule', req.query_params.get('refresh') == '1'))
    return await execute(req, run)


@router.post('/logout')
async def logout(req: Request):
    async def run():
        await asyncio.to_thread(req.app.state.campus_sessions.drop, req.cookies.get(COOKIE, ''))
        response = reply({'authenticated': False})
        response.delete_cookie(COOKIE, path='/campus', httponly=True,
                               secure=req.url.scheme == 'https', samesite='strict')
        return response
    return await execute(req, run)
