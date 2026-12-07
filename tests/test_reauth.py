"""学校后续核验协议回归。模拟响应，不发送真实验证码或使用学生账号。"""
import asyncio
import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_campus as fixtures
from test_campus import AUTH, FORM, LOGIN_URL, FakeHTTP, response
from service.ehall import CampusError, EhallClient
from service.reauth import method_description, normalize_method, parse_params
from api import campus

REAUTH = AUTH + 'reAuthCheck'
SUBMIT = AUTH + 'reAuthCheck/reAuthSubmit.do'
INFO = 'https://ehall.xidian.edu.cn/jsonp/userInfo.json'


def page(method='19', **extra):
    params = {'reAuthType': method, 'service': 'https://ehall.xidian.edu.cn/login',
              'isMultifactor': True, 'reAuthUserId': 'school-session-user',
              'pwdEncryptSalt': '1234567890abcdef', **extra}
    return response(REAUTH, text='<script>var reAuthParams = ' + json.dumps(params) + ';</script>')


class ReauthTests(unittest.TestCase):
    def test_reauth_child_route_and_session_path_are_recognized(self):
        for route in ['reAuthCheck/reAuthCheck.do', 'reAuthCheck;jsessionid=PRIVATE']:
            client=EhallClient(FakeHTTP())
            school_page=page('4');school_page.url=AUTH+route
            self.assertTrue(client.adopt_reauth(school_page))
            state=client.connection_state()
            self.assertEqual(state['verification']['label'],'企业微信验证码')
            self.assertNotIn('PRIVATE',json.dumps(state))

    def test_application_step_can_request_enterprise_wechat_without_new_password(self):
        client=EhallClient(FakeHTTP([page('4')]))
        client.authenticated=True
        state=client.schedule()
        self.assertEqual(state['state'],'reauth_required')
        self.assertEqual(state['verification']['label'],'企业微信验证码')
        self.assertFalse(client.authenticated)
        self.assertEqual(len(client.http.calls),1)
        self.assertEqual(client.schedule()['state'],'reauth_required')
        self.assertEqual(len(client.http.calls),1)

    def test_wechat_send_uses_current_school_account_and_exact_channel(self):
        client=self.pending('4',items=[response(AUTH+'dynamicCode/getDynamicCodeByReauth.do',{'res':'wechat_success'})])
        self.assertTrue(client.send_reauth_code()['sent'])
        self.assertEqual(client.http.calls[0][2]['data'],{
            'userName':'school-session-user','authCodeTypeName':'reAuthWChatDynamicCodeType'})
        self.assertFalse(client.authenticated)

    def test_wechat_code_submission_resumes_school_application_and_checks_portal(self):
        from service.ehall import COURSE_ROOT
        landing=COURSE_ROOT+'*default/index.do?amp_sec_version_=1&gid_=SYNTHETIC'
        client=self.pending('4', service='https://ehall.xidian.edu.cn/appShow?appId=4770397878132218',items=[
            response(SUBMIT,{'code':1}),response(landing),response(INFO,{'hasLogin':True})])
        state=client.verify_reauth('123456')
        self.assertEqual(state['state'],'authenticated')
        self.assertEqual(client.http.calls[0][2]['data']['reAuthType'],'4')
        self.assertEqual(client.http.calls[0][2]['data']['dynamicCode'],'123456')
        self.assertEqual(client.course_referer,landing)
        self.assertNotIn('SYNTHETIC',json.dumps(state))

    def test_data_request_redirect_to_wechat_is_pending_verification(self):
        from service.ehall import COURSE_ROOT
        school_page=page('4');school_page.url=AUTH+'reAuthCheck/reAuthCheck.do'
        client=EhallClient(FakeHTTP([response(COURSE_ROOT+'*default/index.do'),school_page]))
        client.authenticated=True
        self.assertEqual(client.schedule()['state'],'reauth_required')
        self.assertEqual(len(client.http.calls),2)

    def pending(self, method='19', items=(), **extra):
        client = EhallClient(FakeHTTP(items))
        self.assertTrue(client.adopt_reauth(page(method, **extra)))
        return client

    def test_literal_parser_supports_school_strings_and_service_array(self):
        params = parse_params('var reAuthParams={reAuthType:"19",service:["https://ehall.xidian.edu.cn/login"],otpIsBind:false,reAuthDec19:\'本次登录\\n提示\'};')
        self.assertEqual(params['service'], 'https://ehall.xidian.edu.cn/login')
        self.assertEqual(params['reAuthDec19'], '本次登录\n提示')
        self.assertFalse(params['otpIsBind'])

    def test_parser_rejects_expressions_duplicate_and_truncated_parameters(self):
        for source in ['{reAuthType:fetch("evil")}', '{reAuthType:"19",reAuthType:"2"}',
                       '{reAuthType:"19" + "2"}', '{reAuthType:"19",   ',
                       '{service:"x"}', '{reAuthType:"19",service:["a","b"]}']:
            with self.subTest(source=source), self.assertRaises(ValueError):
                parse_params('var reAuthParams=' + source)

    def test_notice_is_plain_text_without_script(self):
        label = method_description({'reAuthType':'19','reAuthDec19':'<p>请确认</p><script>secret()</script>'})['label']
        self.assertEqual(label, '请确认')

    def test_school_init_defaults_and_anomaly_follow_password_branch(self):
        self.assertEqual(normalize_method({'reAuthType':'7'}), '2')
        self.assertEqual(normalize_method({'reAuthType':'19','ipAnomaly':'1'}), '2')
        self.assertEqual(normalize_method({'reAuthType':'3','ipAnomaly':'0'}), '3')

    def test_login_captures_followup_before_portal_probe(self):
        http = FakeHTTP([response(LOGIN_URL,text=FORM), response(AUTH+'checkNeedCaptcha.htl',{'isNeed':False}), page()])
        client = EhallClient(http)
        state = client.login('teststudent', 'test-password')
        self.assertEqual(state['state'], 'reauth_required')
        self.assertEqual(len(http.calls), 3)
        self.assertFalse(client.authenticated)
        self.assertNotIn('school-session-user', json.dumps(state))
        self.assertNotIn('1234567890abcdef', json.dumps(state))
        self.assertNotIn('test-password', repr(client.__dict__))

    def test_pending_state_is_resumed_without_resending_login(self):
        client = self.pending('3')
        self.assertEqual(client.login('different', 'irrelevant')['verification']['kind'], 'code')
        self.assertEqual(client.http.calls, [])

    def test_wrong_route_never_adopts_lookalike_parameters(self):
        client = EhallClient(FakeHTTP())
        fake = page(); fake.url = 'https://ehall.xidian.edu.cn/authserver/reAuthCheck'
        self.assertFalse(client.adopt_reauth(fake))

    def test_service_redirect_still_has_allowlist(self):
        with self.assertRaises(CampusError): self.pending(service='https://example.invalid/steal')

    def test_notice_requires_user_confirmation(self):
        client = self.pending()
        with self.assertRaises(CampusError): client.verify_reauth()
        self.assertEqual(client.http.calls, [])

    def test_notice_only_continues_once_and_requires_portal_proof(self):
        client = self.pending(items=[response(SUBMIT,{'code':1}), response('https://ehall.xidian.edu.cn/new/index.html'), response(INFO,{'hasLogin':True})])
        self.assertEqual(client.verify_reauth(acknowledged=True)['state'], 'authenticated')
        data = client.http.calls[0][2]['data']
        self.assertEqual(data['reAuthType'], '19')
        self.assertEqual(data['skipTmpReAuth'], 'false')
        self.assertEqual(data['password'], '')
        self.assertIsNone(client.reauth)

    def test_success_ack_without_portal_proof_is_not_authenticated(self):
        client = self.pending(items=[response(SUBMIT,{'code':1}), response(LOGIN_URL,text='未登录'), response(INFO,{'hasLogin':False})])
        with self.assertRaises(CampusError): client.verify_reauth(acknowledged=True)
        self.assertFalse(client.authenticated)

    def test_next_factor_is_preserved_after_notice(self):
        client = self.pending(items=[response(SUBMIT,{'code':1}), page('3')])
        state = client.verify_reauth(acknowledged=True)
        self.assertEqual(state['state'], 'reauth_required')
        self.assertEqual(state['verification']['kind'], 'code')
        self.assertFalse(client.authenticated)

    def test_password_recheck_uses_encryption_not_notice(self):
        client = self.pending('2', items=[response(SUBMIT, {'code':'reAuth_failed','msg':'PRIVATE SERVER DETAIL'})])
        with self.assertRaises(CampusError) as raised: client.verify_reauth('test-password', True)
        self.assertNotIn('PRIVATE', str(raised.exception))
        payload = client.http.calls[0][2]['data']
        self.assertEqual(payload['reAuthType'], '2')
        self.assertNotEqual(payload['password'], 'test-password')
        self.assertEqual(payload['isMultifactor'], 'true')
        self.assertIsNotNone(client.reauth)

    def test_code_recipient_and_channel_come_only_from_school(self):
        client = self.pending('11', items=[response(AUTH+'dynamicCode/getDynamicCodeByReauth.do', {'res':'success','codeTime':120,'mobile':'PRIVATE PHONE'})])
        result = client.send_reauth_code()
        self.assertTrue(result['sent'])
        self.assertNotIn('PRIVATE', json.dumps(result))
        self.assertEqual(client.http.calls[0][2]['data'], {'userName':'school-session-user','authCodeTypeName':'reAuthEmailDynamicCodeType'})
        with self.assertRaises(CampusError) as raised: client.send_reauth_code()
        self.assertEqual(raised.exception.code,'reauth_cooldown')
        self.assertEqual(len(client.http.calls),1)

    def test_dynamic_code_failure_preserves_selected_method(self):
        client = self.pending('3', items=[response(SUBMIT,{'code':'reAuth_failed'})])
        with self.assertRaises(CampusError): client.verify_reauth('123456')
        payload = client.http.calls[0][2]['data']
        self.assertEqual(payload['reAuthType'],'3')
        self.assertEqual(payload['dynamicCode'],'123456')
        self.assertEqual(payload['password'],'')
        self.assertEqual(client.connection_state()['verification']['kind'],'code')

    def test_otp_requires_six_digits_and_does_not_enroll(self):
        client = self.pending('10', otpIsBind=True)
        with self.assertRaises(CampusError): client.verify_reauth('12')
        self.assertEqual(client.http.calls,[])
        for fields in [{'otpIsBind':False},{'_isBindOtp':False}]:
            client = self.pending('10', **fields)
            self.assertEqual(client.connection_state()['verification']['kind'],'unsupported')
            with self.assertRaises(CampusError): client.verify_reauth('123456')
            self.assertEqual(client.http.calls,[])

    def test_unsupported_factor_cannot_be_confirmed_as_notice(self):
        for method in ['6','14','20','real_person_plugin_TEST']:
            client = self.pending(method)
            with self.assertRaises(CampusError): client.verify_reauth(acknowledged=True)
            self.assertEqual(client.http.calls,[])

    def test_expired_context_cannot_be_submitted(self):
        client = self.pending(); client.reauth_expires = time.monotonic()-1
        with self.assertRaises(CampusError) as raised: client.verify_reauth(acknowledged=True)
        self.assertEqual(raised.exception.code,'reauth_expired')
        self.assertIsNone(client.reauth)
        self.assertEqual(client.http.calls,[])

    def test_close_discards_followup_account_context(self):
        client = self.pending(); client.close()
        self.assertIsNone(client.reauth)
        self.assertEqual(client.reauth_send_after,0)


class ReauthAPITests(unittest.TestCase):
    setUp = fixtures.APITests.setUp
    tearDown = fixtures.APITests.tearDown
    request = fixtures.APITests.request
    def test_session_resumes_pending_factor_without_leaking_params(self):
        self.store.get(self.sid).adopt_reauth(page('3'))
        result = asyncio.run(campus.session(self.request()))
        self.assertEqual(json.loads(result.body)['state'],'reauth_required')
        self.assertNotIn(b'school-session-user',result.body)

    def test_client_cannot_change_method_or_recipient(self):
        for payload in [{'value':'123456','reAuthType':'19'}, {'userName':'other-account'}]:
            handler = campus.verify_reauth if 'value' in payload else campus.send_reauth_code
            result = asyncio.run(handler(self.request(payload)))
            self.assertEqual(result.status_code,400)
            self.assertEqual(self.store.get(self.sid).http.calls,[])

    def test_invalid_verification_never_echoes_secret(self):
        result=asyncio.run(campus.verify_reauth(self.request({'value':'SECRET'*10})))
        self.assertEqual(result.status_code,400)
        self.assertNotIn(b'SECRET',result.body)

    def test_mfa_endpoints_require_same_origin(self):
        for handler in [campus.send_reauth_code,campus.verify_reauth]:
            result=asyncio.run(handler(self.request({},headers={'origin':'https://example.invalid'})))
            self.assertEqual(result.status_code,403)


if __name__ == '__main__': unittest.main()
