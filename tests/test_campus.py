"""学校连接器与凭据边界回归。全部离线，不使用真实学校账号。"""
import asyncio
import base64
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import campus
from service.ehall import (AUTH, COURSE_ENTRY, COURSE_QUERY, CampusError, CampusSessions,
                           EhallClient, LoginForm, checked_url, encrypt_password, parse_courses,
                           captcha_image, browser_fingerprint)

LOGIN_URL = AUTH + 'login?service=https%3A%2F%2Fehall.xidian.edu.cn%2Flogin'
FORM = '''<form id="other"><input type="hidden" name="cllt" value="fidoLogin"></form>
<script>var captchaSwitch = "2";</script><form id="pwdFromId" action="/authserver/login">
<input type="hidden" name="execution" value="e1s1"><input type="hidden" name="cllt" value="userNameLogin">
<input type="hidden" name="_eventId" value="submit"><input id="pwdEncryptSalt" value="1234567890abcdef">
</form>'''


def response(url, data=None, text='', status=200, location=None):
    r = requests.Response(); r.url = url; r.status_code = status
    r._content = (json.dumps(data) if data is not None else text).encode()
    if location:
        r.headers['Location'] = location
    return r


class FakeHTTP:
    def __init__(self, items=()):
        self.items = list(items); self.calls = []; self.headers = {}; self.cookies = requests.cookies.RequestsCookieJar(); self.closed = False

    def request(self, method, url, **kwargs):
        captured = {**kwargs}
        if 'data' in captured: captured['data'] = dict(captured['data'])
        self.calls.append((method, url, captured))
        if not self.items: raise AssertionError('意外的外部请求')
        reply = self.items.pop(0)
        self.cookies.update(reply.cookies)
        return reply

    def close(self): self.closed = True


class ConnectorTests(unittest.TestCase):
    def test_script_translation_does_not_imply_extra_verification(self):
        html = '<html><title>统一身份认证平台</title><script>var text="身份核验";</script><p>登录暂未完成</p></html>'
        client = EhallClient(FakeHTTP())
        with self.assertRaises(CampusError) as raised: client.login_page_error(response(LOGIN_URL, text=html), 'test')
        self.assertEqual(raised.exception.code, 'reconnect_required')

    def test_script_inside_error_container_is_not_an_active_authentication_notice(self):
        html = '<div id="showErrorTip"><script>var msg="二次认证";</script></div>'
        client = EhallClient(FakeHTTP())
        with self.assertRaises(CampusError) as raised: client.login_page_error(response(LOGIN_URL, text=html), 'test')
        self.assertEqual(raised.exception.code, 'reconnect_required')

    def test_browser_init_happens_in_same_school_session_before_login(self):
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'bfp/info', {'success': True})])
        client = EhallClient(http); client.configure_browser('A'*32, 'NativeBrowser/test')
        client.prepare()
        self.assertEqual(http.headers['User-Agent'], 'NativeBrowser/test')
        self.assertEqual(http.calls[1][1], AUTH+'bfp/info')
        self.assertEqual(http.calls[1][2]['params'], {'bfp':'A'*32})
        self.assertTrue(client.browser_initialized)
        self.assertFalse(client.authenticated)
        client.close(); self.assertEqual(client.browser_fingerprint, '')

    def test_device_identifier_does_not_mark_user_authenticated(self):
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'bfp/info', {'success': True}),
                         response(AUTH+'checkNeedCaptcha.htl', {'isNeed': True})])
        client = EhallClient(http); client.configure_browser('B'*32, 'NativeBrowser/test')
        self.assertEqual(client.login('teststudent','test-secret')['state'], 'captcha_required')
        self.assertFalse(client.authenticated)
        self.assertTrue(all(call[0]=='GET' for call in http.calls))

    def test_empty_browser_init_response_is_confirmed_by_school_cookie(self):
        ack=response(AUTH+'bfp/info',text='')
        ack.cookies.set('MULTIFACTOR_BROWSER_FINGERPRINT','A'*32,domain='ids.xidian.edu.cn',path='/')
        client=EhallClient(FakeHTTP([response(LOGIN_URL,text=FORM),ack]))
        client.configure_browser('A'*32,'NativeBrowser/test');client.prepare()
        self.assertTrue(client.browser_initialized)
        self.assertFalse(client.authenticated)

    def test_empty_browser_init_without_cookie_is_not_success(self):
        client=EhallClient(FakeHTTP([response(LOGIN_URL,text=FORM),response(AUTH+'bfp/info',text='')]))
        client.configure_browser('A'*32,'NativeBrowser/test')
        with self.assertRaises(CampusError) as raised:client.prepare()
        self.assertEqual(raised.exception.code,'browser_init_failed')
        self.assertFalse(client.browser_initialized)

    def test_fingerprint_keeps_javascript_number_format(self):
        ctx={key:'-' for key in ['browser','engine','os','cpu','device_type','device_model','device_vendor','platform','language']}
        ctx.update(hardware_concurrency=8,max_touch_points=0,device_memory=8,
                   canvas_png=base64.b64encode(b'\x89PNG\r\n\x1a\nTEST').decode())
        first=browser_fingerprint(ctx)
        # 用 Node crypto 独立计算的学校 MD5 拼接协议固定向量。
        self.assertEqual(first, 'D18C643187C37E811470D6C35483C184')
        ctx['device_memory']=8.0
        self.assertEqual(first,browser_fingerprint(ctx))
        ctx['device_memory']=0.5
        self.assertNotEqual(first,browser_fingerprint(ctx))

    def test_fingerprint_rejects_non_canvas_data(self):
        with self.assertRaises(CampusError): browser_fingerprint({'canvas_png':base64.b64encode(b'not PNG').decode()})

    def test_mixed_jpeg_background_and_png_piece_are_supported(self):
        payload = {'bigImage': base64.b64encode(b'\xff\xd8\xff\xe0JPEG').decode(),
                   'smallImage': base64.b64encode(b'\x89PNG\r\n\x1a\nDATA' + b'1234567890abcdef').decode()}
        http = FakeHTTP([response(AUTH+'common/openSliderCaptcha.htl', payload)])
        client = EhallClient(http); client.pending_username = 'teststudent'
        result = client.captcha()
        self.assertTrue(result['background'].startswith('data:image/jpeg;base64,'))
        self.assertTrue(result['piece'].startswith('data:image/png;base64,'))
        self.assertEqual(client.captcha_key, '1234567890abcdef')
        self.assertFalse(client.captcha_verified)
        self.assertNotIn('1234567890abcdef', json.dumps(result))

    def test_non_image_and_malformed_base64_are_rejected(self):
        for raw in [base64.b64encode(b'<svg onload="alert(1)">').decode(), '%%%invalid', '', None]:
            with self.assertRaises((ValueError, TypeError)):
                captcha_image(raw)

    def test_only_password_form_is_parsed(self):
        form = LoginForm(FORM)
        self.assertEqual(form.fields['cllt'], 'userNameLogin')
        self.assertEqual(form.salt, '1234567890abcdef')
        self.assertEqual(form.fields['execution'], 'e1s1')

    def test_school_aes_protocol_uses_random_prefix_and_pkcs7(self):
        with patch('service.ehall.secrets.choice', return_value='A'):
            encoded = encrypt_password('测试密码', '1234567890abcdef')
        decryptor = Cipher(algorithms.AES(b'1234567890abcdef'), modes.CBC(b'A'*16)).decryptor()
        padded = decryptor.update(base64.b64decode(encoded)) + decryptor.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        self.assertEqual(unpadder.update(padded) + unpadder.finalize(), b'A'*64 + '测试密码'.encode())

    def test_missing_salt_never_falls_back_to_plaintext(self):
        with self.assertRaises(CampusError): encrypt_password('test-password', '')

    def test_redirects_cannot_forward_credentials_to_other_hosts(self):
        http = FakeHTTP([response(AUTH+'login', status=302, location='https://example.invalid/steal')])
        with self.assertRaises(CampusError): EhallClient(http).request('POST', AUTH+'login', data={'password': 'cipher'})
        self.assertEqual(len(http.calls), 1)
        for url in ['http://ids.xidian.edu.cn/authserver/login', 'https://ids.xidian.edu.cn:8443/login', 'https://evil@ids.xidian.edu.cn/login', 'https://ids.xidian.edu.cn:bad/login']:
            with self.assertRaises(CampusError): checked_url(url)

    def test_307_never_reposts_credentials(self):
        http = FakeHTTP([response(AUTH+'login', status=307, location=AUTH+'other')])
        with self.assertRaises(CampusError): EhallClient(http).request('POST', AUTH+'login', data={'password': 'cipher'})
        self.assertEqual(len(http.calls), 1)

    def test_captcha_blocks_login_post_until_manual_verification(self):
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'checkNeedCaptcha.htl', {'isNeed': True})])
        client = EhallClient(http)
        self.assertEqual(client.login('teststudent', 'secret'), {'state': 'captcha_required'})
        self.assertTrue(all(call[0] == 'GET' for call in http.calls))
        self.assertNotIn('secret', repr(client.__dict__))
        self.assertFalse(client.authenticated)

    def test_login_requires_verified_portal_session_and_posts_no_plain_password(self):
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'checkNeedCaptcha.htl', {'isNeed': False}),
                         response('https://ehall.xidian.edu.cn/new/index.html'),
                         response('https://ehall.xidian.edu.cn/jsonp/userInfo.json', {'hasLogin': True})])
        client = EhallClient(http)
        self.assertEqual(client.login('teststudent', 'plain-test-secret')['state'], 'authenticated')
        post = http.calls[2][2]['data']
        self.assertEqual(post['cllt'], 'userNameLogin')
        self.assertNotIn('passwordText', post)
        self.assertNotIn('plain-test-secret', repr(post))
        self.assertNotIn('plain-test-secret', repr(client.__dict__))

    def test_expired_captcha_proof_does_not_submit_login(self):
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'checkNeedCaptcha.htl', {'isNeed': True})])
        client = EhallClient(http); client.pending_username = 'a'; client.captcha_verified = True
        client.captcha_verified_at = time.monotonic() - 121
        self.assertEqual(client.login('a', 'secret')['state'], 'captcha_required')
        self.assertEqual(len(http.calls), 2)

    def test_verified_captcha_submits_original_form_without_rechecking(self):
        http = FakeHTTP([response('https://ehall.xidian.edu.cn/new/index.html'),
                         response('https://ehall.xidian.edu.cn/jsonp/userInfo.json', {'hasLogin': True})])
        client = EhallClient(http); client.adopt_form(response(LOGIN_URL, text=FORM))
        client.pending_username = 'teststudent'; client.captcha_verified = True
        client.captcha_verified_at = time.monotonic()
        self.assertEqual(client.login('teststudent', 'test-secret')['state'], 'authenticated')
        self.assertEqual(http.calls[0][0], 'POST')
        self.assertEqual(http.calls[0][2]['data']['execution'], 'e1s1')
        self.assertFalse(any('checkNeedCaptcha' in call[1] for call in http.calls))
        self.assertFalse(client.captcha_verified)

    def test_captcha_proof_cannot_be_used_for_another_username(self):
        http = FakeHTTP([response(AUTH+'checkNeedCaptcha.htl', {'isNeed': True})])
        client = EhallClient(http); client.adopt_form(response(LOGIN_URL, text=FORM))
        client.pending_username = 'first'; client.captcha_verified = True
        client.captcha_verified_at = time.monotonic()
        self.assertEqual(client.login('other', 'test-secret')['state'], 'captcha_required')
        self.assertEqual(http.calls[0][0], 'GET')
        self.assertFalse(client.captcha_verified)

    def test_existing_sso_session_is_verified_instead_of_treated_as_changed_page(self):
        http = FakeHTTP([response('https://ehall.xidian.edu.cn/new/index.html', text='<h1>portal</h1>'),
                         response('https://ehall.xidian.edu.cn/jsonp/userInfo.json', {'hasLogin': True})])
        client = EhallClient(http)
        self.assertEqual(client.login('teststudent', 'test-secret')['state'], 'authenticated')
        self.assertTrue(all(call[0] == 'GET' for call in http.calls))

    def test_retry_preserves_execution_from_failed_login_response(self):
        failed = FORM.replace('e1s1', 'e1s2') + '<span id="showErrorTip">账号或密码不正确</span>'
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'checkNeedCaptcha.htl', {'isNeed': False}),
                         response(LOGIN_URL, text=failed), response(AUTH+'checkNeedCaptcha.htl', {'isNeed': False}),
                         response('https://ehall.xidian.edu.cn/new/index.html'),
                         response('https://ehall.xidian.edu.cn/jsonp/userInfo.json', {'hasLogin': True})])
        client = EhallClient(http)
        with self.assertRaises(CampusError) as raised: client.login('teststudent', 'wrong-secret')
        self.assertEqual(raised.exception.code, 'invalid_credentials')
        self.assertEqual(client.form.fields['execution'], 'e1s2')
        self.assertEqual(client.login('teststudent', 'correct-test-secret')['state'], 'authenticated')
        self.assertEqual(http.calls[4][2]['data']['execution'], 'e1s2')

    def test_unknown_login_page_never_implies_authenticated(self):
        http = FakeHTTP([response(LOGIN_URL, text='<h1>unknown</h1>'), response(LOGIN_URL, text=FORM)])
        client = EhallClient(http)
        with self.assertRaises(CampusError) as raised: client.login('teststudent', 'test-secret')
        self.assertEqual(raised.exception.code, 'reconnect_required')
        self.assertFalse(client.authenticated)
        self.assertTrue(all(call[0] == 'GET' for call in http.calls))

    def test_password_form_can_be_identified_when_its_html_id_changes(self):
        updated = FORM.replace('pwdFromId', 'newPasswordForm')
        updated = updated.replace('<input id="pwdEncryptSalt"', '<input name="username"><input name="passwordText"><input name="password" type="hidden"><input id="pwdEncryptSalt"')
        form = LoginForm(updated)
        self.assertTrue(form.found)
        self.assertEqual(form.fields['cllt'], 'userNameLogin')

    def test_additional_school_verification_is_explicitly_reported(self):
        client = EhallClient(FakeHTTP())
        with self.assertRaises(CampusError) as raised:
            client.login_page_error(response(LOGIN_URL, text='<h1>请完成身份核验</h1>'), 'test')
        self.assertEqual(raised.exception.code, 'school_verification_required')
        self.assertFalse(client.authenticated)

    def test_diagnostic_logging_never_includes_school_page_or_account(self):
        client = EhallClient(FakeHTTP())
        with self.assertLogs('service.ehall', level='WARNING') as logs:
            with self.assertRaises(CampusError):
                client.login_page_error(response(LOGIN_URL, text='<p>private-student private-password</p>'), 'test')
        self.assertNotIn('private-student', str(logs.output))
        self.assertNotIn('private-password', str(logs.output))

    def test_unknown_response_never_means_no_courses(self):
        for payload in [{}, {'error': 'expired'}, {'datas': {'xsllsykb': {'rows': []}}},
                        {'datas': {'xsllsykb': {'rows': [], 'extParams': {'code': -1}}}}]:
            with self.assertRaises(CampusError): parse_courses(payload)
        self.assertEqual(parse_courses({'datas': {'xsllsykb': {'rows': [], 'extParams': {'code': 1}}}}), [])

    def test_course_mapping_does_not_expose_other_student_fields(self):
        rows = [{'KCM': '高等数学', 'SKXQ': 1, 'KSJC': 3, 'JSJC': 4, 'JASMC': 'A101', 'XH': 'private-student'}]
        courses = parse_courses({'datas': {'xsllsykb': {'rows': rows, 'extParams': {'code': 1}}}})
        self.assertEqual(courses[0]['course'], '高等数学')
        self.assertEqual(courses[0]['location'], 'A101')
        self.assertNotIn('private-student', repr(courses))

    def test_redirect_to_authentication_is_expired_not_empty_schedule(self):
        client = EhallClient(FakeHTTP([response(LOGIN_URL, text=FORM)])); client.authenticated = True
        with self.assertRaises(CampusError) as raised: client.schedule()
        self.assertEqual(raised.exception.code, 'login_expired'); self.assertFalse(client.authenticated)

    def test_each_user_has_a_separate_cookie_jar_and_expiry_closes_it(self):
        store = CampusSessions(factory=lambda: EhallClient(FakeHTTP()))
        a, b = store.create(), store.create()
        first, second = store.get(a), store.get(b)
        first.http.cookies.set('school', 'private')
        self.assertEqual(len(second.http.cookies), 0)
        store.entries[a].expires_at = 0
        self.assertIsNone(store.get(a)); self.assertTrue(first.http.closed)
        self.assertEqual(len(first.http.cookies), 0); store.close()


class APITests(unittest.TestCase):
    def setUp(self):
        self.store = CampusSessions(factory=lambda: EhallClient(FakeHTTP()))
        self.sid = self.store.create()
        self.app = SimpleNamespace(state=SimpleNamespace(campus_sessions=self.store))
        campus.rate_limit = campus.RateLimit()

    def tearDown(self): self.store.close()

    def request(self, payload=None, headers=None, scheme='http', query=''):
        data = json.dumps(payload).encode() if payload is not None else b''
        async def receive(): return {'type': 'http.request', 'body': data, 'more_body': False}
        base = {'host': 'localhost:8000', 'x-campus-client': 'mobile-web', 'cookie': f'{campus.COOKIE}={self.sid}'}
        base.update(headers or {})
        return Request({'type': 'http', 'method': 'POST', 'scheme': scheme, 'path': '/campus/login',
                        'query_string': query.encode(), 'headers': [(k.encode(), v.encode()) for k,v in base.items()],
                        'app': self.app, 'client': ('127.0.0.1', 1234), 'server': ('localhost', 8000)}, receive)

    def test_validation_error_never_echoes_password(self):
        result = asyncio.run(campus.login(self.request({'student_id': 'bad<script>', 'password': 'must-not-echo'})))
        self.assertEqual(result.status_code, 400)
        self.assertNotIn(b'must-not-echo', result.body)

    def test_browser_session_prepares_school_before_password_is_requested(self):
        self.store.close()
        http = FakeHTTP([response(LOGIN_URL, text=FORM), response(AUTH+'bfp/info', {'success':True})])
        self.store = CampusSessions(factory=lambda:EhallClient(http)); self.app.state.campus_sessions = self.store
        ctx={key:'-' for key in ['browser','engine','os','cpu','device_type','device_model','device_vendor','platform','language']}
        ctx.update(hardware_concurrency=8,max_touch_points=0,device_memory=8,
                   canvas_png=base64.b64encode(b'\x89PNG\r\n\x1a\nTEST').decode())
        req=self.request({'browser_context':ctx}, headers={'cookie':'','user-agent':'NativeBrowser/test'})
        result=asyncio.run(campus.session(req))
        self.assertEqual(result.status_code,200)
        client=next(iter(self.store.entries.values())).client
        self.assertTrue(client.browser_initialized);self.assertFalse(client.authenticated)
        self.assertNotIn(ctx['canvas_png'],repr(client.__dict__))

    def test_failed_prepare_discards_new_school_session(self):
        self.store.close()
        client=EhallClient(FakeHTTP())
        self.store=CampusSessions(factory=lambda:client);self.app.state.campus_sessions=self.store
        ctx={key:'-' for key in ['browser','engine','os','cpu','device_type','device_model','device_vendor','platform','language']}
        ctx.update(hardware_concurrency=8,max_touch_points=0,device_memory=8,
                   canvas_png=base64.b64encode(b'\x89PNG\r\n\x1a\nTEST').decode())
        with patch.object(client,'prepare',side_effect=CampusError('school_unavailable','连接失败')):
            result=asyncio.run(campus.session(self.request({'browser_context':ctx},headers={'cookie':''})))
        self.assertEqual(result.status_code,502);self.assertEqual(len(self.store.entries),0)
        self.assertTrue(client.http.closed)

    def test_cross_origin_login_is_rejected(self):
        result = asyncio.run(campus.login(self.request(headers={'origin': 'https://example.invalid'})))
        self.assertEqual(result.status_code, 403)

    def test_phone_credentials_require_opt_in_over_plain_lan_http(self):
        with patch.dict('os.environ', {'CAMPUS_ALLOW_HTTP': 'false'}):
            result = asyncio.run(campus.login(self.request(headers={'host': '192.168.1.10:8000'})))
        self.assertEqual(result.status_code, 426)
        with patch.dict('os.environ', {'CAMPUS_ALLOW_HTTP': 'true'}):
            result = asyncio.run(campus.login(self.request(headers={'host': '192.168.1.10:8000'})))
        self.assertNotEqual(result.status_code, 426)

    def test_http_opt_in_still_rejects_cross_origin_requests(self):
        with patch.dict('os.environ', {'CAMPUS_ALLOW_HTTP': 'true'}):
            result = asyncio.run(campus.login(self.request(headers={'host': '192.168.1.10:8000', 'origin': 'http://example.invalid'})))
        self.assertEqual(result.status_code, 403)

    def test_school_session_cookie_is_httponly_and_secure_under_https(self):
        req = self.request(headers={'cookie': ''}, scheme='https')
        result = asyncio.run(campus.session(req))
        cookie = result.headers['set-cookie']
        self.assertIn('HttpOnly', cookie); self.assertIn('Secure', cookie)
        self.assertIn('SameSite=strict', cookie); self.assertIn('Path=/campus', cookie)
        self.assertEqual(result.headers['cache-control'], 'no-store')

    def test_invalid_query_does_not_contact_school(self):
        result = asyncio.run(campus.schedule(self.request(query='semester=2026-2030-1&week=1')))
        self.assertEqual(result.status_code, 400)
        self.assertEqual(self.store.get(self.sid).http.calls, [])

    def test_unauthenticated_query_is_not_empty_success(self):
        result = asyncio.run(campus.schedule(self.request()))
        self.assertEqual(result.status_code, 401)

    def test_logout_removes_own_cookies_only(self):
        other = self.store.create(); own = self.store.get(self.sid)
        result = asyncio.run(campus.logout(self.request()))
        self.assertEqual(result.status_code, 200); self.assertTrue(own.http.closed)
        self.assertIsNone(self.store.get(self.sid)); self.assertIsNotNone(self.store.get(other))

    def test_attempts_are_rate_limited(self):
        limiter = campus.RateLimit()
        limiter.check('test', limit=1)
        with self.assertRaises(CampusError) as raised: limiter.check('test', limit=1)
        self.assertEqual(raised.exception.status, 429)


if __name__ == '__main__': unittest.main()
