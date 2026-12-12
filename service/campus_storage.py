"""学校会话的加密持久化；不保存密码、验证码、课表或待核验页面。"""
import ctypes
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import requests
from cryptography.fernet import Fernet, InvalidToken

from service.ehall import CampusError, CampusSession, CampusSessions


class WindowsCipher:
    """Windows DPAPI 当前用户密钥；密文拷贝到其他用户/机器后不能直接使用。"""
    def __init__(self):
        from ctypes import wintypes
        class Blob(ctypes.Structure):
            _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]
        self.Blob = Blob
        self.crypt = ctypes.WinDLL('crypt32', use_last_error=True)
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.LocalFree.argtypes = [ctypes.c_void_p]
        self.kernel.LocalFree.restype = ctypes.c_void_p
        for name in ('CryptProtectData', 'CryptUnprotectData'):
            function = getattr(self.crypt, name)
            function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob),
                                ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
            function.restype = wintypes.BOOL

    def transform(self, value, decrypt=False):
        buffer = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
        source = self.Blob(len(value), buffer)
        target = self.Blob()
        function = self.crypt.CryptUnprotectData if decrypt else self.crypt.CryptProtectData
        if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
            raise ValueError('Session encryption unavailable')
        try:
            return ctypes.string_at(target.data, target.size)
        finally:
            self.kernel.LocalFree(target.data)

    def encrypt(self, value): return self.transform(value)
    def decrypt(self, value): return self.transform(value, True)


class EncryptedSessionDB:
    def __init__(self, path, cipher=None):
        if cipher is None:
            if os.name == 'nt':
                cipher = WindowsCipher()
            else:
                key = os.getenv('CAMPUS_SESSION_KEY')
                if not key:
                    raise RuntimeError('非 Windows 部署需配置 CAMPUS_SESSION_KEY，或关闭学校会话持久化。')
                cipher = Fernet(key.encode())
        self.cipher = cipher
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, expires REAL NOT NULL, payload BLOB NOT NULL)')

    @staticmethod
    def key(sid): return hashlib.sha256(sid.encode()).hexdigest()

    def save(self, sid, expires, client):
        cookies = [{key: getattr(cookie, key) for key in ('name', 'value', 'domain', 'path', 'secure', 'expires', 'discard')}
                   for cookie in client.http.cookies]
        payload = {'id': self.key(sid), 'expires': expires, 'cookies': cookies,
                   'user_agent': client.http.headers.get('User-Agent', ''),
                   'fingerprint': client.browser_fingerprint, 'browser_initialized': client.browser_initialized}
        encrypted = self.cipher.encrypt(json.dumps(payload).encode())
        with self.lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO sessions VALUES (?, ?, ?)', (self.key(sid), expires, encrypted))

    def load(self, sid):
        with self.lock:
            row = self.db.execute('SELECT expires, payload FROM sessions WHERE id=?', (self.key(sid),)).fetchone()
        if not row: return None
        try:
            if row[0] <= time.time(): raise ValueError()
            payload = json.loads(self.cipher.decrypt(row[1]))
            if (not isinstance(payload, dict) or payload.get('id') != self.key(sid) or payload.get('expires') != row[0] or
                    not isinstance(payload.get('cookies'), list)): raise ValueError()
            return row[0], payload
        except (ValueError, TypeError, InvalidToken):
            self.delete(sid)
            return None

    def delete(self, sid):
        with self.lock, self.db:
            self.db.execute('DELETE FROM sessions WHERE id=?', (self.key(sid),))

    def cleanup(self):
        with self.lock, self.db:
            self.db.execute('DELETE FROM sessions WHERE expires<=?', (time.time(),))

    def close(self):
        with self.lock: self.db.close()


class PersistentCampusSessions(CampusSessions):
    def __init__(self, path, ttl=7*86400, cipher=None, **kwargs):
        if not 3600 <= ttl <= 30*86400: raise ValueError('学校连接保留时间须在 1 小时至 30 天之间。')
        super().__init__(ttl=ttl, **kwargs)
        self.storage = EncryptedSessionDB(path, cipher)
        self.remembered = set()

    def create(self):
        sid = super().create()
        # 未完成登录的连接仍在 15 分钟内到期，不持久化拼图或追加验证上下文。
        self.entries[sid].expires_at = time.monotonic()+900
        return sid

    def get(self, sid):
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{43}', sid): return None
        with self.lock:
            client = super().get(sid)
            if client: return client
            saved = self.storage.load(sid)
            if not saved: return None
            if len(self.entries) >= self.capacity: return None
            expires, payload = saved
            client = self.factory()
            try:
                for cookie in payload['cookies']:
                    if cookie['domain'].lstrip('.') not in {'ids.xidian.edu.cn','ehall.xidian.edu.cn','xidian.edu.cn'}:
                        raise ValueError()
                    client.http.cookies.set_cookie(requests.cookies.create_cookie(**cookie))
                client.configure_browser(payload['fingerprint'], payload['user_agent'])
                client.browser_initialized = payload['browser_initialized'] is True
                client.needs_validation = True
            except (ValueError, TypeError, KeyError):
                client.close(); self.storage.delete(sid); return None
            self.entries[sid] = CampusSession(client, time.monotonic()+expires-time.time())
            self.remembered.add(sid)
            return client

    def checkpoint(self, sid):
        with self.lock:
            entry = self.entries.get(sid)
            if not entry: return
            with entry.client.lock:
                client = entry.client
                if client.needs_validation: return
                if client.authenticated and not client.reauth:
                    if sid not in self.remembered:
                        entry.expires_at = time.monotonic()+self.ttl
                        self.remembered.add(sid)
                    remaining = entry.expires_at-time.monotonic()
                    if remaining > 0:
                        self.storage.save(sid, time.time()+remaining, client)
                else:
                    self.storage.delete(sid)

    def remaining(self, sid):
        with self.lock:
            entry = self.entries.get(sid)
            if not entry:
                return 0
            limit = self.ttl if sid in self.remembered else 900
            # 浮点加减在同一时刻可能得到 900.0000000001，显示和 Cookie 均不超过保留上限。
            return min(limit, max(0, math.ceil(entry.expires_at-time.monotonic())))

    def drop(self, sid):
        with self.lock:
            super().drop(sid)
            self.storage.delete(sid)
            self.remembered.discard(sid)

    def cleanup(self):
        super().cleanup()
        self.storage.cleanup()

    def close(self):
        with self.lock:
            try:
                for sid, entry in list(self.entries.items()):
                    self.checkpoint(sid)
                    with entry.client.lock: entry.client.close()
            finally:
                self.entries.clear(); self.remembered.clear(); self.storage.close()
