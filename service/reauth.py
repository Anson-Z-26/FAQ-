"""学校 reAuth.js 协议的数据解析；只解析字面量，绝不执行页面脚本。"""
import ast
import json
import re
from html.parser import HTMLParser

FIELDS = {'reAuthType', 'service', 'isMultifactor', 'pwdEncryptSalt', 'reAuthUserId',
          'noneAuthType', 'otpIsBind', '_isBindOtp', 'reAuthDec19', 'ipAnomaly'}
CODE_METHODS = {
    '3': ('手机短信验证码', 'reAuthDynamicCodeType'),
    '4': ('企业微信验证码', 'reAuthWChatDynamicCodeType'),
    '5': ('今日校园验证码', 'reAuthCpdailyDynamicCodeType'),
    '11': ('邮箱验证码', 'reAuthEmailDynamicCodeType'),
    '12': ('钉钉验证码', 'reAuthDingTalkDynamicCodeType'),
    '13': ('WeLink 验证码', 'reAuthWeLinkDynamicCodeType'),
    '15': ('微信公众号验证码', 'reAuthWeChatServiceDynamicCodeType'),
}


def parse_params(html):
    match = re.search(r'\breAuthParams\s*=\s*\{', html)
    if not match:
        raise ValueError('Missing reAuthParams')
    source = html[match.end():match.end() + 65536]
    decoder = json.JSONDecoder()
    index = 0
    result = {}

    def space():
        nonlocal index
        while index < len(source) and source[index].isspace():
            index += 1

    def value():
        nonlocal index
        space()
        if index >= len(source):
            raise ValueError('Truncated literal')
        if source[index] == "'":
            start = index; index += 1
            while index < len(source):
                if source[index] == '\\':
                    index += 2
                elif source[index] == "'":
                    index += 1
                    # literal_eval 仅处理已界定的单个字符串，不接受表达式。
                    return ast.literal_eval(source[start:index]).replace('\\/', '/')
                else:
                    index += 1
            raise ValueError('Unclosed string')
        item, length = decoder.raw_decode(source[index:])
        index += length
        return item

    while index < len(source):
        space()
        if source[index:index+1] == '}':
            if 'reAuthType' not in result:
                raise ValueError('Missing reAuthType')
            return result
        if source[index:index+1] in {'"', "'"}:
            key = value()
        else:
            key_match = re.match(r'[A-Za-z_][A-Za-z0-9_]*', source[index:])
            if not key_match:
                raise ValueError('Invalid property')
            key = key_match.group(); index += len(key)
        space()
        if source[index:index+1] != ':':
            raise ValueError('Missing colon')
        index += 1
        item = value()
        if key in FIELDS:
            if key in result:
                raise ValueError('Duplicate property')
            if isinstance(item, list) and key == 'service' and len(item) == 1:
                item = item[0]
            if not isinstance(item, (str, bool, int, type(None))):
                raise ValueError('Unsupported property')
            result[key] = item
        space()
        if source[index:index+1] == ',':
            index += 1
        elif source[index:index+1] != '}':
            raise ValueError('Invalid separator')
    raise ValueError('Truncated object')


class _PlainText(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts = []; self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style'}: self.skip += 1

    def handle_endtag(self, tag):
        if tag in {'script', 'style'} and self.skip: self.skip -= 1

    def handle_data(self, data):
        if not self.skip: self.parts.append(data)


def plain_notice(value):
    parser = _PlainText(); parser.feed(str(value or ''))
    return ' '.join(''.join(parser.parts).split())[:500]


def method_description(params):
    method = str(params.get('reAuthType') or '2')
    if params.get('noneAuthType') in ('1', 1):
        return {'kind': 'unsupported', 'label': '学校当前没有可用的身份核验方式，请在学校网站处理。'}
    if method == '2':
        return {'kind': 'password', 'label': '学校要求再次确认统一身份认证密码。'}
    if method in CODE_METHODS:
        return {'kind': 'code', 'label': CODE_METHODS[method][0], 'can_send_code': True}
    if method == '10' and params.get('otpIsBind') not in (False, 'false') and params.get('_isBindOtp') not in (False, 'false'):
        return {'kind': 'otp', 'label': '请输入已绑定认证器中的 6 位动态口令。'}
    if method == '19':
        return {'kind': 'notice', 'label': plain_notice(params.get('reAuthDec19')) or '请确认学校的本次登录提示。'}
    return {'kind': 'unsupported', 'label': '学校要求的核验方式暂不支持，请在学校网站处理；本项目不会跳过验证或自动绑定认证器。'}


def normalize_method(params):
    """与学校 initView 的默认密码/异地登录分支保持一致，不切换其他已选因子。"""
    method = str(params.get('reAuthType') or '2')
    try:
        anomaly = int(params.get('ipAnomaly') or 0) > 0
    except (ValueError, TypeError):
        raise ValueError('Invalid ipAnomaly') from None
    return '2' if anomaly or method == '7' else method
