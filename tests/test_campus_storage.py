"""会话跨重启、加密、失效与退出回归；不使用真实学校账号。"""
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from cryptography.fernet import Fernet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.ehall import EhallClient
from service.campus_storage import PersistentCampusSessions, WindowsCipher
import test_campus as fixtures
from test_campus import FakeHTTP, response
from test_reauth import page
from api import campus


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'sessions.sqlite3'
        self.cipher=Fernet(Fernet.generate_key())
        self.store=self.open()

    def open(self, items=()):
        return PersistentCampusSessions(self.path,cipher=self.cipher,factory=lambda:EhallClient(FakeHTTP(items)))

    def tearDown(self):
        if self.store: self.store.close()
        self.tmp.cleanup()

    def saved(self):
        sid=self.store.create();client=self.store.get(sid)
        client.authenticated=True
        client.http.cookies.set('TEST_SCHOOL_COOKIE','PRIVATE_COOKIE_VALUE',domain='ids.xidian.edu.cn',path='/')
        client.configure_browser('TEST_FINGERPRINT','Test Browser')
        self.store.checkpoint(sid)
        return sid,client

    def test_restart_restores_cookies_but_requires_school_validation(self):
        sid,client=self.saved()
        self.store.close()
        self.store=self.open([response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':True})])
        restored=self.store.get(sid)
        self.assertFalse(restored.authenticated)
        self.assertTrue(restored.needs_validation)
        self.assertEqual(restored.http.cookies.get('TEST_SCHOOL_COOKIE'),'PRIVATE_COOKIE_VALUE')
        self.assertEqual(restored.resume()['state'],'authenticated')
        self.assertFalse(restored.needs_validation)

    def test_database_contains_no_plaintext_cookie_or_browser_token(self):
        sid,client=self.saved()
        client.schedule_cache={'course':'PRIVATE_COURSE'}
        self.store.checkpoint(sid)
        raw=self.path.read_bytes()
        for value in [sid,'PRIVATE_COOKIE_VALUE','PRIVATE_COURSE','Test Browser']:
            self.assertNotIn(value.encode(),raw)
        encrypted=self.store.storage.db.execute('SELECT payload FROM sessions').fetchone()[0]
        data=json.loads(self.cipher.decrypt(encrypted))
        self.assertEqual(set(data),{'id','expires','cookies','user_agent','fingerprint','browser_initialized'})

    def test_logout_revokes_persisted_connection_across_restart(self):
        sid,_=self.saved();self.store.drop(sid)
        self.store.close();self.store=self.open()
        self.assertIsNone(self.store.get(sid))

    def test_incomplete_verification_is_never_persisted(self):
        sid=self.store.create();client=self.store.get(sid)
        client.adopt_reauth(page('4'))
        self.store.checkpoint(sid)
        self.assertIsNone(self.store.storage.load(sid))
        self.assertLessEqual(self.store.remaining(sid),900)

    def test_cookie_refresh_never_extends_absolute_retention(self):
        sid,_=self.saved()
        expires=self.store.entries[sid].expires_at
        self.store.checkpoint(sid)
        self.assertEqual(self.store.entries[sid].expires_at,expires)
        self.assertGreater(self.store.remaining(sid),6*86400)

    def test_remaining_never_exceeds_retention_due_to_float_rounding(self):
        sid=self.store.create()
        with patch('service.campus_storage.time.monotonic',return_value=1000000.0):
            self.store.entries[sid].expires_at=1000900.0000000001
            self.assertEqual(self.store.remaining(sid),900)
            self.store.remembered.add(sid)
            self.store.entries[sid].expires_at=1000000.0+self.store.ttl+0.000000001
            self.assertEqual(self.store.remaining(sid),self.store.ttl)
            self.store.entries[sid].expires_at=999999.0
            self.assertEqual(self.store.remaining(sid),0)

    def test_school_expiry_invalidates_disk_copy(self):
        sid,_=self.saved();self.store.close()
        self.store=self.open([response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':False})])
        restored=self.store.get(sid)
        self.assertFalse(restored.resume()['authenticated'])
        self.assertEqual(len(restored.http.cookies),0)
        self.store.checkpoint(sid)
        self.assertIsNone(self.store.storage.load(sid))

    def test_local_expiry_deletes_connection(self):
        sid,_=self.saved();self.store.entries[sid].expires_at=0
        self.assertIsNone(self.store.get(sid))
        self.assertIsNone(self.store.storage.load(sid))

    def test_tampered_or_swapped_ciphertext_cannot_restore_another_user(self):
        sid,_=self.saved();other=self.store.create()
        with self.store.storage.db:
            self.store.storage.db.execute('INSERT INTO sessions SELECT ?,expires,payload FROM sessions WHERE id=?',
                (self.store.storage.key(other),self.store.storage.key(sid)))
        self.assertIsNone(self.store.storage.load(other))
        with self.store.storage.db:
            self.store.storage.db.execute('UPDATE sessions SET payload=? WHERE id=?',(b'corrupt',self.store.storage.key(sid)))
        self.assertIsNone(self.store.storage.load(sid))

    @unittest.skipUnless(os.name=='nt','Windows DPAPI')
    def test_native_windows_cipher_roundtrip_and_tamper_detection(self):
        encrypted=WindowsCipher().encrypt(b'test-session-secret')
        self.assertNotIn(b'test-session-secret',encrypted)
        self.assertEqual(WindowsCipher().decrypt(encrypted),b'test-session-secret')
        with self.assertRaises(ValueError): WindowsCipher().decrypt(encrypted[:-1])


class PersistentAPITests(unittest.TestCase):
    request=fixtures.APITests.request

    def test_login_sets_long_cookie_and_logout_deletes_durable_session(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            self.store=PersistentCampusSessions(Path(folder)/'sessions.db',cipher=Fernet(Fernet.generate_key()),factory=lambda:EhallClient(FakeHTTP()))
            self.sid=self.store.create()
            self.app=SimpleNamespace(state=SimpleNamespace(campus_sessions=self.store))
            campus.rate_limit=campus.RateLimit()
            client=self.store.get(self.sid)
            def login(*args):client.authenticated=True;return {'state':'authenticated'}
            with patch.object(client,'login',side_effect=login):
                result=asyncio.run(campus.login(self.request({'student_id':'teststudent','password':'test-password'})))
            self.assertEqual(result.status_code,200)
            self.assertIn('Max-Age=604800',result.headers['set-cookie'])
            self.assertIsNotNone(self.store.storage.load(self.sid))
            result=asyncio.run(campus.logout(self.request()))
            self.assertIn('Max-Age=0',result.headers['set-cookie'])
            self.assertIsNone(self.store.storage.load(self.sid))
            self.store.close()


if __name__=='__main__':unittest.main()
