"""西电 eHall 只读连接器。学校 Cookie 仅保留在服务端，不保存密码。

登录协议依据学校当前公开 login.js / encrypt.js；个人课表响应仍须用本人账号联调。
不会执行学校返回的脚本、绕过验证码或把凭据交给模型。
"""
import base64
import json
import hashlib
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

import requests
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from service.reauth import CODE_METHODS, method_description, normalize_method, parse_params
from service.timetable import build_timetable, semester_from

PORTAL = 'https://ehall.xidian.edu.cn/new/index.html'
AUTH = 'https://ids.xidian.edu.cn/authserver/'
COURSE_ENTRY = 'https://ehall.xidian.edu.cn/appShow?appId=4770397878132218'
COURSE_ROOT = 'https://ehall.xidian.edu.cn/jwapp/sys/wdkb/'
COURSE_QUERY = COURSE_ROOT + 'modules/xskcb/xskcb.do'
ALLOWED_HOSTS = {'ehall.xidian.edu.cn', 'ids.xidian.edu.cn'}
AES_CHARS = 'ABCDEFGHJKMNPQRSTWXYZabcdefhijkmnprstwxyz2345678'
log = logging.getLogger(__name__)


class CampusError(Exception):
    def __init__(self, code, message, status=502):
        super().__init__(message)
        self.code, self.status = code, status


class LoginForm(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.active = None
        self.forms = []
        self.found = False
        self.fields = {}
        self.salt = ''
        self.action = ''
        self.feed(html)
        for form in self.forms:
            if (form['id'] == 'pwdFromId' or
                    {'username', 'passwordText', 'password'} <= form['names']):
                self.found = True
                self.fields, self.salt, self.action = form['fields'], form['salt'], form['action']
                break

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form':
            self.active = {'id': a.get('id'), 'action': a.get('action', ''),
                           'fields': {}, 'salt': '', 'names': set()}
            self.forms.append(self.active)
        if self.active is not None and tag == 'input':
            self.active['names'].add(a.get('name'))
            if a.get('id') == 'pwdEncryptSalt':
                self.active['salt'] = a.get('value', '')
            if a.get('type') == 'hidden' and a.get('name') not in (None, 'password', 'passwordText', 'username'):
                self.active['fields'][a['name']] = a.get('value', '')

    def handle_endtag(self, tag):
        if tag == 'form':
            self.active = None


class LoginNotice(HTMLParser):
    """只提取页面错误容器用于分类，不将学校原文或账户信息回传/写日志。"""
    def __init__(self, html):
        super().__init__()
        self.depth = 0
        self.skip = 0
        self.parts = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag in {'input', 'br', 'img', 'meta', 'link', 'hr'}:
            return
        if tag in {'script', 'style', 'noscript'}:
            self.skip += 1
        if self.depth:
            self.depth += 1
        elif dict(attrs).get('id') in {'showErrorTip', 'msg', 'errorMsg', 'formErrorTip'}:
            self.depth = 1

    def handle_endtag(self, tag):
        if tag in {'script', 'style', 'noscript'} and self.skip:
            self.skip -= 1
        if tag not in {'input', 'br', 'img', 'meta', 'link', 'hr'} and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth and not self.skip:
            self.parts.append(data)


class LoginStructure(HTMLParser):
    """仅收集静态控件和资源路径，不收集 input 值、账号、手机号或页面正文。"""
    def __init__(self, html):
        super().__init__()
        self.skip = 0
        self.heading = 0
        self.headings = []
        self.names = set()
        self.assets = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in {'script', 'style', 'noscript'}:
            self.skip += 1
        if tag in {'title', 'h1', 'h2', 'h3', 'legend'}:
            self.heading += 1
        if tag == 'input' and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,39}', a.get('name', '')):
            self.names.add(a['name'])
        if tag == 'script' and a.get('src'):
            path = urlsplit(a['src']).path
            if (re.fullmatch(r'/authserver/[A-Za-z0-9_./-]{1,250}\.js', path) and
                    ('/static/' in path or '/assets/' in path)):
                self.assets.append(path)

    def handle_endtag(self, tag):
        if tag in {'script', 'style', 'noscript'} and self.skip:
            self.skip -= 1
        if tag in {'title', 'h1', 'h2', 'h3', 'legend'} and self.heading:
            self.heading -= 1

    def handle_data(self, text):
        if self.heading and not self.skip:
            self.headings.append(text)


def browser_fingerprint(context):
    """学校 common-header.js 的设备标识算法；只用于协议兼容，不作为认证凭据。"""
    try:
        png = base64.b64decode(context['canvas_png'], validate=True)
        if not png.startswith(b'\x89PNG\r\n\x1a\n') or len(png) > 20000:
            raise ValueError()
        names = ['browser', 'engine', 'os', 'cpu', 'device_type', 'device_model', 'device_vendor',
                 'platform', 'language', 'hardware_concurrency', 'max_touch_points', 'device_memory']
        def js_string(value):
            return str(int(value)) if isinstance(value, (int, float)) and float(value).is_integer() else str(value)
        items = [js_string(context[name]) for name in names]
        items.append(hashlib.md5(png, usedforsecurity=False).hexdigest().upper())
        return hashlib.md5('|'.join(items).encode(), usedforsecurity=False).hexdigest().upper()
    except (KeyError, ValueError, TypeError):
        raise CampusError('browser_context_invalid', '浏览器设备信息不可用，请重新打开课表入口。', 400) from None


def encrypt_password(password, salt):
    """与学校 encryptAES 一致：64字符随机前缀、AES-CBC、PKCS7、Base64。"""
    key = salt.strip().encode('utf-8')
    if len(key) not in (16, 24, 32):
        raise CampusError('login_changed', '学校登录参数发生变化，请稍后重试。')
    prefix = ''.join(secrets.choice(AES_CHARS) for _ in range(64))
    iv = ''.join(secrets.choice(AES_CHARS) for _ in range(16)).encode()
    padder = padding.PKCS7(128).padder()
    plain = padder.update((prefix + password).encode()) + padder.finalize()
    encryptor = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    return base64.b64encode(encryptor.update(plain) + encryptor.finalize()).decode()


def captcha_image(value):
    """按图片实际文件头识别格式；学校当前返回 JPEG 背景与 PNG 拼图。"""
    if not isinstance(value, str) or not 0 < len(value) < 800000:
        raise ValueError('Invalid captcha image')
    raw = base64.b64decode(value, validate=True)
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):
        mime = 'image/png'
    elif raw.startswith(b'\xff\xd8\xff'):
        mime = 'image/jpeg'
    else:
        raise ValueError('Unsupported captcha image')
    return f'data:{mime};base64,{value}', raw


def checked_url(url):
    try:
        p = urlsplit(url)
        allowed = (p.scheme == 'https' and p.hostname in ALLOWED_HOSTS and
                   p.port in (None, 443) and not p.username and not p.password)
    except ValueError:
        allowed = False
    if not allowed:
        raise CampusError('unexpected_redirect', '学校登录跳转到了未支持的地址，已停止请求。')
    return url


def parse_courses(data):
    """仅接受已知 eHall 数据封装；登录页、错误 JSON、未知结构绝不视为无课。"""
    try:
        block = data['datas']['xsllsykb']
        rows = block['rows']
    except (KeyError, TypeError):
        raise CampusError('schedule_changed', '学校课表接口返回了未识别的数据，需要联调适配。') from None
    if not isinstance(rows, list) or len(rows) > 1000:
        raise CampusError('schedule_changed', '学校课表数据格式异常。')
    ext = block.get('extParams', {})
    if ext.get('code') not in (1, '1'):
        raise CampusError('schedule_failed', '学校未成功返回课表，请稍后重试。')
    courses = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('KCM'), str) or not row['KCM'].strip():
            raise CampusError('schedule_changed', '课程字段需要联调适配，暂不展示不完整课表。')
        def value(*names):
            for name in names:
                if row.get(name) is not None:
                    return str(row[name])[:1000]
            return ''
        courses.append({'course': value('KCM'), 'weekday': value('SKXQ'),
                        'start_period': value('KSJC'), 'end_period': value('JSJC'),
                        'location': value('JASMC', 'SKDD'), 'teacher': value('SKJS', 'JSXM'),
                        'weeks': value('ZCMC', 'SKZC')})
    return courses


class EhallClient:
    def __init__(self, http=None):
        self.http = http or requests.Session()
        self.http.headers.update({'User-Agent': 'CampusAssistant/1.0 (personal timetable)',
                                  'Accept': 'application/json,text/html;q=0.9'})
        self.authenticated = False
        self.needs_validation = False
        self.login_url = ''
        self.form = None
        self.captcha_mode = ''
        self.pending_username = ''
        self.captcha_key = ''
        self.captcha_verified = False
        self.captcha_verified_at = 0
        self.browser_fingerprint = ''
        self.browser_initialized = False
        self.reauth = None
        self.reauth_expires = 0
        self.reauth_send_after = 0
        self.schedule_cache = None
        self.schedule_cached_at = 0
        self.course_referer = ''
        self.lock = threading.RLock()

    def configure_browser(self, fingerprint, user_agent):
        # 不复制学校浏览器 Cookie、不生成“已信任设备”凭据；学校继续决定是否放行。
        self.browser_fingerprint = fingerprint
        if user_agent and len(user_agent) <= 1024 and '\r' not in user_agent and '\n' not in user_agent:
            self.http.headers['User-Agent'] = user_agent

    def request(self, method, url, **kwargs):
        # requests 的自动跳转可能把登录流程带到未预期站点，逐跳校验。
        for _ in range(8):
            checked_url(url)
            try:
                response = self.http.request(method, url, timeout=(5, 15),
                                             allow_redirects=False, **kwargs)
            except requests.RequestException:
                log.warning('campus_request network_error=True')
                raise CampusError('school_unavailable', '暂时无法连接学校系统，请检查校园网或稍后重试。') from None
            if response.status_code in (301, 302, 303, 307, 308):
                target = checked_url(urljoin(url, response.headers.get('Location', '')))
                if method != 'GET' and response.status_code in (307, 308):
                    raise CampusError('unexpected_redirect', '学校要求重新发送登录信息，已停止请求。')
                method, url, kwargs = 'GET', target, {}
                continue
            if response.status_code >= 400:
                # 路径可能携带 ;jsessionid，诊断只保留已知静态课表地址，不记录重定向 URL。
                path = urlsplit(url).path
                route = path if (path.startswith('/jwapp/sys/wdkb/') and re.fullmatch(r'[A-Za-z0-9_./*-]{1,180}', path)) else '<school>'
                log.warning('campus_request http_status=%s course_route=%s', response.status_code, route)
                if path == '/appShow' or path.startswith('/jwapp/sys/wdkb/'):
                    if response.status_code in (401, 403):
                        raise CampusError('schedule_access_denied', '学校未授权当前课表请求，请重新连接后重试；若仍失败，请检查学校官网课表应用是否可用。', 502)
                    raise CampusError('schedule_http_error', f'学校课表服务返回 HTTP {response.status_code}，请稍后点击刷新课表。', 502)
                raise CampusError('school_unavailable', '学校系统暂时无法完成请求，请稍后重试。')
            response.encoding = 'utf-8'
            return response
        raise CampusError('redirect_loop', '学校登录跳转次数异常，请稍后重试。')

    def prepare(self):
        response = self.request('GET', 'https://ehall.xidian.edu.cn/login', params={'service': PORTAL})
        if self.adopt_reauth(response):
            return
        form = LoginForm(response.text)
        if not form.found or not form.salt or not form.fields.get('execution'):
            # 已有学校 SSO 会话时 /login 可能直接回到门户，不再含密码表单。
            if self.portal_authenticated():
                self.mark_authenticated()
                return
            if self.reauth:
                return
            self.login_page_error(response, 'prepare')
        self.adopt_form(response)
        if self.browser_fingerprint and not self.browser_initialized:
            response = self.request('GET', AUTH + 'bfp/info', params={'bfp': self.browser_fingerprint},
                                    headers={'X-Requested-With': 'XMLHttpRequest', 'Referer': self.login_url})
            try:
                ack = response.json()
                valid = isinstance(ack, dict) and ack.get('success') is True
            except ValueError:
                # 学校当前响应为 HTTP 200 空正文，设备标识由 Set-Cookie 确认。
                valid = not response.text.strip() and any(
                    cookie.name == 'MULTIFACTOR_BROWSER_FINGERPRINT' and
                    cookie.value == self.browser_fingerprint and
                    cookie.domain.lstrip('.') == 'ids.xidian.edu.cn'
                    for cookie in self.http.cookies)
            if not valid or urlsplit(response.url).path != '/authserver/bfp/info':
                raise CampusError('browser_init_failed', '学校浏览器识别初始化失败，请重新连接。')
            self.browser_initialized = True

    def portal_authenticated(self):
        response = self.request('GET', 'https://ehall.xidian.edu.cn/jsonp/userInfo.json')
        if self.adopt_reauth(response):
            return False
        if urlsplit(response.url).hostname != 'ehall.xidian.edu.cn':
            return False
        try:
            data = response.json()
        except ValueError:
            return False
        return isinstance(data, dict) and data.get('hasLogin') is True

    def mark_authenticated(self):
        self.needs_validation = False
        self.authenticated = True
        self.form = None
        self.pending_username = self.captcha_key = ''
        self.captcha_verified = False
        self.clear_reauth()

    def resume(self):
        if self.needs_validation:
            if self.portal_authenticated():
                self.mark_authenticated()
            else:
                self.needs_validation = False
                self.authenticated = False
                if not self.reauth:
                    self.http.cookies.clear()
                    self.browser_initialized = False
        return self.connection_state()

    def clear_reauth(self):
        self.reauth = None
        self.reauth_expires = self.reauth_send_after = 0

    def adopt_reauth(self, response):
        page = urlsplit(response.url)
        # CAS 可给路径添加 ;jsessionid，也可使用 reAuthCheck 下的子路由。
        path = '/'.join(part.split(';', 1)[0] for part in page.path.split('/')).rstrip('/')
        if page.hostname != 'ids.xidian.edu.cn' or not (path == '/authserver/reAuthCheck' or path.startswith('/authserver/reAuthCheck/')):
            return False
        try:
            params = parse_params(response.text)
            service = params.get('service') or ''
            if not isinstance(service, str):
                raise ValueError()
            if service:
                checked_url(service)
            method = normalize_method(params)
            if not re.fullmatch(r'[A-Za-z0-9_]{1,60}', method):
                raise ValueError()
            params['reAuthType'] = method
        except (ValueError, TypeError, SyntaxError):
            log.warning('campus_reauth parameters_unrecognized=True')
            raise CampusError('reauth_changed', '已识别到学校后续身份核验，但核验参数格式尚未适配，请到学校网站查看课表。', 409) from None
        self.reauth = params
        self.reauth_expires = time.monotonic() + 300
        self.reauth_send_after = 0
        self.form = None
        self.authenticated = False
        self.pending_username = self.captcha_key = ''
        self.captcha_verified = False
        self.schedule_cache = None
        self.course_referer = ''
        log.info('campus_reauth kind=%s', method_description(params)['kind'])
        return True

    def connection_state(self):
        if self.reauth and time.monotonic() >= self.reauth_expires:
            self.clear_reauth()
            raise CampusError('reauth_expired', '学校身份核验已过期，请重新连接学校。', 401)
        state = {'authenticated': self.authenticated,
                 'state': 'authenticated' if self.authenticated else 'login_required'}
        if self.reauth:
            state.update(state='reauth_required', verification={
                **method_description(self.reauth),
                'retry_after': max(0, int(self.reauth_send_after - time.monotonic() + 0.999))})
        return state

    def require_reauth(self):
        self.connection_state()
        if not self.reauth:
            raise CampusError('reauth_expired', '没有待处理的学校核验，请重新连接学校。', 409)
        return self.reauth, method_description(self.reauth)['kind']

    def reauth_json(self, path, data):
        response = self.request('POST', AUTH + path, data=data, headers={
            'Origin': 'https://ids.xidian.edu.cn', 'Referer': AUTH + 'reAuthCheck',
            'X-Requested-With': 'XMLHttpRequest'})
        returned_path = '/'.join(part.split(';', 1)[0] for part in urlsplit(response.url).path.split('/'))
        if (urlsplit(response.url).hostname != 'ids.xidian.edu.cn' or
                returned_path != '/authserver/' + path):
            raise CampusError('reauth_expired', '学校核验会话已变化，请重新连接。', 401)
        try:
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError()
            return result
        except ValueError:
            raise CampusError('reauth_changed', '学校核验接口未返回可识别的数据，请重新连接。', 409) from None

    def send_reauth_code(self):
        params, kind = self.require_reauth()
        if kind != 'code' or not isinstance(params.get('reAuthUserId'), str) or not params['reAuthUserId']:
            raise CampusError('reauth_unsupported', '当前学校核验不支持发送验证码。', 409)
        if time.monotonic() < self.reauth_send_after:
            raise CampusError('reauth_cooldown', '验证码已申请，请稍后再试。', 429)
        # 收件账号和验证码类型仅使用学校当前会话参数，客户端不能指定。
        self.reauth_send_after = time.monotonic() + 60
        result = self.reauth_json('dynamicCode/getDynamicCodeByReauth.do', {
            'userName': params['reAuthUserId'], 'authCodeTypeName': CODE_METHODS[params['reAuthType']][1]})
        try:
            seconds = min(300, max(60, int(result.get('codeTime', 120))))
        except (ValueError, TypeError):
            seconds = 120
        self.reauth_send_after = time.monotonic() + seconds
        if result.get('res') not in ('success', 'wechat_success', 'cpdaily_success', 'other_success'):
            raise CampusError('reauth_send_failed', '学校暂未发送验证码，请稍后重试或到学校网站处理。', 409)
        return {'sent': True, 'retry_after': seconds}

    def verify_reauth(self, value='', acknowledged=False):
        params, kind = self.require_reauth()
        if kind == 'unsupported':
            raise CampusError('reauth_unsupported', method_description(params)['label'], 409)
        value = value.strip()
        payload = {'service': params.get('service') or '', 'reAuthType': params['reAuthType'],
                   'isMultifactor': params.get('isMultifactor', ''), 'password': '', 'dynamicCode': '',
                   'uuid': '', 'answer1': '', 'answer2': '', 'otpCode': '', 'skipTmpReAuth': 'false'}
        if isinstance(payload['isMultifactor'], bool):
            payload['isMultifactor'] = str(payload['isMultifactor']).lower()
        if kind == 'password':
            if not 1 <= len(value) <= 32:
                raise CampusError('invalid_input', '请填写统一身份认证密码。', 400)
            payload['password'] = encrypt_password(value, str(params.get('pwdEncryptSalt') or ''))
        elif kind in {'code', 'otp'}:
            if not re.fullmatch(r'[0-9]{6}' if kind == 'otp' else r'[A-Za-z0-9]{4,12}', value):
                raise CampusError('invalid_input', '请检查验证码格式。', 400)
            payload['otpCode' if kind == 'otp' else 'dynamicCode'] = value
        elif kind == 'notice':
            if not acknowledged:
                raise CampusError('invalid_input', '请先阅读并确认学校的登录提示。', 400)
            payload['isMultifactor'] = 'true'
        try:
            result = self.reauth_json('reAuthCheck/reAuthSubmit.do', payload)
        finally:
            payload.clear()
        if result.get('code') in ('reAuth_failed', 'reAuth_unauthorized'):
            raise CampusError('reauth_failed', '学校未通过本次核验，请检查密码或验证码后重试。', 401)
        # 接口应答不等于登录成功，必须沿官方跳转并核实门户本人会话。
        response = self.request('GET', AUTH + 'login', params={'service': params.get('service') or ''})
        self.clear_reauth()
        if self.adopt_reauth(response):
            return self.connection_state()
        if (urlsplit(response.url).hostname == 'ehall.xidian.edu.cn' and
                urlsplit(response.url).path.startswith('/jwapp/sys/wdkb/')):
            # 仅保留本连接由学校返回的应用地址，不能从官网浏览器复制 gid/Cookie。
            self.course_referer = checked_url(response.url)
        if self.portal_authenticated():
            self.mark_authenticated()
            return self.connection_state()
        if self.reauth:
            return self.connection_state()
        self.login_page_error(response, 'reauth_complete')

    def login_page_error(self, response, stage):
        form = LoginForm(response.text)
        structure = LoginStructure(response.text)
        # 只记录布尔结构，不记录响应正文、Cookie、URL查询参数、学号或密码。
        log.warning('campus_login stage=%s password_form=%s execution=%s salt=%s',
                    stage, form.found, bool(form.fields.get('execution')), bool(form.salt))
        log.warning('campus_login fields=%s assets=%s browser_initialized=%s',
                    sorted(structure.names), structure.assets[-5:], self.browser_initialized)
        segment = urlsplit(response.url).path.strip('/').split('/')
        route = ('/authserver/' + segment[1]) if (len(segment) >= 2 and segment[0] == 'authserver' and
            re.fullmatch(r'[A-Za-z][A-Za-z_-]{0,40}(?:\.(?:do|htl|html))?', segment[1])) else '<other>'
        log.warning('campus_login page_route=%s', route)
        notice = ''.join(LoginNotice(response.text).parts)
        for keywords, code, message in [
            (('密码已过期', '密码过期', '强制修改密码'), 'password_expired', '学校要求先修改过期密码，请在学校官网办理。'),
            (('账户锁定', '账号锁定', '已被锁定', '账号已冻结'), 'account_locked', '学校账号已被锁定，请在学校官网核实。'),
            (('验证码错误', '验证码不正确', '验证码失效', '验证已过期'), 'captcha_rejected', '学校未接受本次验证，请重新登录并完成拼图。'),
            (('用户名或密码', '账号或密码', '密码错误', '密码不正确'), 'invalid_credentials', '学校提示账号或密码不正确，请核对统一身份认证密码。'),
        ]:
            if any(word in notice for word in keywords):
                raise CampusError(code, message, 401)
        # 脚本/注释中的通用翻译文案不代表当前需要认证，必须有对应标题或错误容器。
        verification_text = notice + ''.join(structure.headings)
        if any(word in verification_text for word in ('二次认证', '多因子认证', '身份核验', '登录保护验证')):
            raise CampusError('school_verification_required', '学校要求额外身份验证，当前连接器尚不支持该步骤，请到学校网站查看课表。', 409)
        if form.found and form.salt and form.fields.get('execution'):
            raise CampusError('login_failed', '学校尚未确认登录成功。请核对账号信息，或点击重新连接后再试。', 401)
        raise CampusError('reconnect_required', '学校当前返回的登录状态无法识别，请点击重新连接。', 409)

    def adopt_form(self, response):
        form = LoginForm(response.text)
        if not form.found or not form.fields.get('execution') or not form.salt:
            raise CampusError('login_changed', '学校登录页面发生变化，需要更新连接器。')
        action = checked_url(urljoin(response.url, form.action))
        if urlsplit(action).hostname != 'ids.xidian.edu.cn' or urlsplit(action).path != '/authserver/login':
            raise CampusError('login_changed', '学校登录表单地址异常。')
        service = parse_qs(urlsplit(response.url).query).get('service', [])
        self.login_url = action + ('?' + urlencode({'service': service[0]}) if service else '')
        self.form = form
        mode = re.search(r'var\s+captchaSwitch\s*=\s*[\'"]([12])[\'"]', response.text)
        self.captcha_mode = mode.group(1) if mode else ''

    def json_request(self, method, url, **kwargs):
        response = self.request(method, url, **kwargs)
        if self.adopt_reauth(response):
            raise CampusError('school_reauth_pending', '学校需要完成后续身份核验。', 409)
        if urlsplit(response.url).hostname == 'ids.xidian.edu.cn':
            self.authenticated = False
            raise CampusError('login_expired', '学校登录已过期，请重新登录。', 401)
        try:
            data = response.json()
        except ValueError:
            raise CampusError('schedule_changed', '学校接口未返回可识别的数据，请稍后重试。') from None
        if not isinstance(data, dict):
            raise CampusError('schedule_changed', '学校接口数据格式发生变化。')
        return data

    def login(self, username, password):
        if self.authenticated:
            return {'state': 'authenticated'}
        if self.reauth:
            return self.connection_state()
        if not self.form:
            self.prepare()
        if self.authenticated:
            return {'state': 'authenticated'}
        if self.reauth:
            return self.connection_state()
        verified = (self.pending_username == username and self.captcha_verified and
                    time.monotonic() - self.captcha_verified_at < 120)
        if not verified:
            response = self.request('GET', AUTH + 'checkNeedCaptcha.htl', params={'username': username},
                                    headers={'X-Requested-With': 'XMLHttpRequest'})
            try:
                flags = response.json()
            except ValueError:
                raise CampusError('login_changed', '暂时无法确认学校验证码状态。') from None
            if not isinstance(flags, dict) or type(flags.get('isNeed')) is not bool:
                raise CampusError('login_changed', '学校验证码协议发生变化。')
            if flags.get('isNeedActive'):
                raise CampusError('activation_required', '请先到学校统一身份认证网站完成账号激活。', 409)
            if flags['isNeed']:
                self.pending_username = username
                self.captcha_verified = False
                if self.captcha_mode != '2':
                    raise CampusError('captcha_unsupported', '学校要求其他形式的验证，当前连接器尚不支持。', 409)
                return {'state': 'captcha_required'}
        # 与学校前端一致：手动验证通过后直接提交原表单，避免额外检查改变验证状态。
        self.captcha_verified = False
        fields = {**self.form.fields, 'username': username, 'captcha': '',
                  'password': encrypt_password(password, self.form.salt)}
        response = self.request('POST', self.login_url, data=fields,
                                headers={'Origin': 'https://ids.xidian.edu.cn', 'Referer': self.login_url})
        # 不保留包含密码密文的 PreparedRequest，连接器自身也不保存密码。
        fields.clear()
        self.form = None
        if self.adopt_reauth(response):
            return self.connection_state()
        if urlsplit(response.url).hostname == 'ids.xidian.edu.cn':
            returned_form = LoginForm(response.text)
            if returned_form.found and returned_form.salt and returned_form.fields.get('execution'):
                # 失败响应里含有下一次尝试需要的动态 execution，不丢弃后盲目重开流程。
                self.adopt_form(response)
                self.login_page_error(response, 'submit')
        if not self.portal_authenticated():
            if self.reauth:
                return self.connection_state()
            self.login_page_error(response, 'portal_check')
        self.mark_authenticated()
        return {'state': 'authenticated'}

    def captcha(self):
        if not self.pending_username or self.authenticated:
            raise CampusError('captcha_not_ready', '请先提交登录信息。', 409)
        response = self.request('GET', AUTH + 'common/openSliderCaptcha.htl')
        try:
            payload = response.json()
            big, small = payload['bigImage'], payload['smallImage']
            background, _ = captcha_image(big)
            piece, small_bytes = captcha_image(small)
            key = small_bytes[-16:].decode('latin-1')
            if len(key.encode('utf-8')) != 16:
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            raise CampusError('captcha_changed', '学校验证码加载失败，请刷新重试。') from None
        self.captcha_key, self.captcha_verified = key, False
        return {'background': background, 'piece': piece}

    def verify_captcha(self, canvas_length, move_length, tracks):
        if not self.captcha_key or not self.pending_username:
            raise CampusError('captcha_expired', '验证码已过期，请刷新。', 409)
        data = {'canvasLength': canvas_length, 'moveLength': move_length, 'tracks': tracks}
        sign = encrypt_password(json.dumps(data, separators=(',', ':')), self.captcha_key)
        response = self.request('POST', AUTH + 'common/verifySliderCaptcha.htl', data={'sign': sign})
        self.captcha_key = ''
        try:
            success = response.json().get('errorCode') in (1, '1')
        except (ValueError, AttributeError):
            success = False
        self.captcha_verified = success
        self.captcha_verified_at = time.monotonic() if success else 0
        if not success:
            raise CampusError('captcha_failed', '拼图未通过，请刷新后重试。', 409)
        return {'verified': True}

    def schedule(self, force=False):
        if self.reauth:
            return self.connection_state()
        if not self.authenticated:
            raise CampusError('login_required', '请先登录学校账号。', 401)
        if not force and self.schedule_cache is not None and time.monotonic()-self.schedule_cached_at < 60:
            return self.schedule_cache
        try:
            return self._read_schedule()
        except CampusError as exc:
            if exc.code != 'schedule_access_denied':
                raise
        # 门户登录和课表应用授权独立。仅对授权拒绝恢复一次，不重发密码或验证码。
        self.course_referer = ''
        self.schedule_cache = None
        self.schedule_cached_at = 0
        log.warning('campus_schedule authorization_recovery=True')
        if not self.portal_authenticated():
            self.authenticated = False
            if self.reauth:
                return self.connection_state()
            raise CampusError('login_expired', '学校门户登录已过期，请重新连接学校账号。', 401)
        try:
            return self._read_schedule()
        except CampusError as exc:
            self.course_referer = ''
            if exc.code == 'schedule_access_denied':
                raise CampusError('schedule_access_denied',
                                  '学校门户登录有效，但恢复课表应用授权后仍被拒绝。请稍后重连，或到学校官网检查课表应用是否可用。', 502) from None
            raise

    def _read_schedule(self):
        # 必须从门户 appShow 进入，建立课表应用会话，再读取同一会话的个人数据。
        entry = self.request('GET', COURSE_ENTRY, headers={'Referer': PORTAL, 'Accept': 'text/html,application/xhtml+xml'})
        if self.adopt_reauth(entry):
            return self.connection_state()
        if urlsplit(entry.url).hostname == 'ids.xidian.edu.cn':
            self.authenticated = False
            raise CampusError('login_expired', '学校登录已过期，请重新登录。', 401)
        if (urlsplit(entry.url).hostname != 'ehall.xidian.edu.cn' or
                not urlsplit(entry.url).path.startswith('/jwapp/sys/wdkb/')):
            raise CampusError('schedule_app_not_ready', '学校尚未建立课表应用会话，请在学校官网核实课表入口。', 409)
        self.course_referer = checked_url(entry.url)
        def query(path, data):
            return self.json_request('POST', COURSE_ROOT + path, data=data, headers={
                'Referer': self.course_referer, 'Origin': 'https://ehall.xidian.edu.cn',
                'X-Requested-With': 'XMLHttpRequest'})
        stage = 'semester'
        try:
            semester = semester_from(query('modules/jshkcb/dqxnxq.do', {}))
            stage = 'calendar'
            calendar = query('modules/jshkcb/cxjcs.do', {'XN': semester[:9], 'XQ': semester[-1]})
            stage = 'courses'
            data = query('modules/xskcb/xskcb.do', {'XNXQDM': semester})
            stage = 'unarranged'
            pending = query('modules/xskcb/cxxsllsywpk.do', {'XNXQDM': semester})
            stage = 'changes'
            changes = query('modules/xskcb/xsdkkc.do', {'XNXQDM': semester, '*order': '-SQSJ'})
            stage = 'parse'
            result = build_timetable(semester, calendar, data, pending, changes)
        except (ValueError, TypeError, KeyError):
            log.warning('campus_schedule stage=%s response_structure_unrecognized=True', stage)
            raise CampusError('schedule_changed', '学校课表数据格式尚未适配，暂时无法展示；请在学校官网查看并反馈此提示。') from None
        except CampusError as exc:
            if exc.code == 'school_reauth_pending':
                return self.connection_state()
            log.warning('campus_schedule stage=%s code=%s', stage, exc.code)
            raise
        result['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.schedule_cache, self.schedule_cached_at = result, time.monotonic()
        return result

    def close(self):
        self.course_referer = ''
        self.schedule_cache = None
        self.schedule_cached_at = 0
        self.clear_reauth()
        self.authenticated = False
        self.form = None
        self.pending_username = self.captcha_key = ''
        self.captcha_verified = False
        self.browser_fingerprint = ''
        self.browser_initialized = False
        self.http.cookies.clear()
        self.http.close()


@dataclass
class CampusSession:
    client: EhallClient = field(repr=False)
    expires_at: float


class CampusSessions:
    """单进程、15分钟固定到期；不存密码、课表或学校 Cookie 到磁盘。"""
    def __init__(self, factory=EhallClient, ttl=900, capacity=128):
        self.factory, self.ttl, self.capacity = factory, ttl, capacity
        self.entries = {}
        self.lock = threading.RLock()

    def _purge(self):
        now = time.monotonic()
        for sid in list(self.entries):
            if self.entries[sid].expires_at <= now:
                self.drop(sid)

    def create(self):
        with self.lock:
            self._purge()
            if len(self.entries) >= self.capacity:
                raise CampusError('busy', '课表服务繁忙，请稍后重试。', 503)
            sid = secrets.token_urlsafe(32)
            self.entries[sid] = CampusSession(self.factory(), time.monotonic() + self.ttl)
            return sid

    def get(self, sid):
        with self.lock:
            self._purge()
            entry = self.entries.get(sid)
            return entry.client if entry else None

    def cleanup(self):
        with self.lock:
            self._purge()

    def drop(self, sid):
        with self.lock:
            entry = self.entries.pop(sid, None)
            if entry:
                with entry.client.lock:
                    entry.client.close()

    def close(self):
        with self.lock:
            for sid in list(self.entries):
                self.drop(sid)
