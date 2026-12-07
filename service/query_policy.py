"""校内知识库的适用范围和缺少上下文的查询检查。"""
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryDecision:
    reason: str
    message: str

    @property
    def clarification_required(self):
        return self.reason == "needs_context"


def normalized(text):
    return unicodedata.normalize("NFKC", text or "").strip().casefold()


# 简称不一定含“大学”，单独识别。全名还会通过后面的名称检查。
_SCHOOL_SHORT_NAMES = {
    "北大": "北京大学", "清华": "清华大学", "西邮": "西安邮电大学",
    "北邮": "北京邮电大学", "西交": "西安交通大学", "上交": "上海交通大学",
    "复旦": "复旦大学", "浙大": "浙江大学", "南大": "南京大学",
    "武大": "武汉大学", "中科大": "中国科学技术大学", "哈工大": "哈尔滨工业大学",
    "pku": "北京大学", "tsinghua": "清华大学",
}
_CONTEXT_ONLY = re.compile(
    r"^(?:(?:哪个|哪一个|哪种)(?:用于|用来|是用来)?(?:排名|算分|计算)?(?:的)?|"
    r"(?:会不会|会|能|要)?(?:被)?(?:记过|处分|退学|开除)|"
    r"(?:这个|那个|它|这项|那项)(?:(?:有|是|能|会|可以|需要|要|在哪|什么时候|多少钱|怎么|如何).{0,12})?)(?:吗|呢|啊|呀)?$"
)


def needs_context(query):
    text = re.sub(r"[\s，。？！,.?!]", "", normalized(query))
    return bool(_CONTEXT_ONLY.fullmatch(text))


def foreign_school(query, school, aliases=()):
    """保守检查显式校名；泛称学院、大学英语等不视为其他学校。"""
    text = normalized(query)
    allowed = {normalized(school), *(normalized(a) for a in aliases if a)}
    for name in sorted(allowed, key=len, reverse=True):
        if name:
            text = re.sub(re.escape(name), " ", text)
    for short, full in _SCHOOL_SHORT_NAMES.items():
        if normalized(short) in allowed or normalized(full) in allowed:
            continue
        pattern = re.escape(short) if not short.isascii() else rf"(?<![a-z0-9]){short}(?![a-z0-9])"
        if re.search(pattern, text):
            return full
    # 非贪婪匹配，避免“北京大学和西电”的后一个校名掩盖前一个。
    for match in re.finditer(r"[\u4e00-\u9fff]{2,24}?大学", text):
        name = match.group()
        if re.search(r"(?:哪所|哪些|什么|其他|其它|所有|这所|那所|各所|我的|我们|咱们|本|贵|该|某|某某|一名|在|上|读|考)大学$", name):
            continue
        if text[match.end():].startswith("生"):
            continue
        if text[match.end():].startswith(("英语", "物理", "化学", "数学", "语文", "体育", "计算机")) and re.search(r"(?:高级|中级|初级|普通|创新|基础|综合|本科|学|修|选|的|本校|我们)大学$", name):
            continue
        name = re.sub(r"^(?:请问|我想知道|我想问|想问|告诉我|关于|咨询|在|去|和|与|对比|那)+", "", name)
        if len(name) > 2:
            return name
    return ""


def mentions_own_school(query, settings):
    text = normalized(query)
    names = (settings.knowledge_school, *settings.school_aliases)
    return any(re.search(re.escape(normalized(name)) if not name.isascii()
                         else rf"(?<![a-z0-9]){re.escape(normalized(name))}(?![a-z0-9])", text)
               for name in names if name)


def check_query(query, settings, *, clarify=True, history=()):
    if not getattr(settings, "query_policy_enabled", True):
        return None
    school = getattr(settings, "knowledge_school", "西安电子科技大学")
    other = foreign_school(query, school, getattr(settings, "school_aliases", ("西电", "XDU")))
    # 对话继承最近一次用户明确指定的学校。不能从拒答文本里的“仅覆盖本校”
    # 推断用户已切回本校；只有用户自己的校名或新会话才能改变这个范围。
    if not other and history and not mentions_own_school(query, settings):
        for turn in reversed(history):
            previous = turn.get("question", "")
            other = foreign_school(previous, school, settings.school_aliases)
            if other or mentions_own_school(previous, settings):
                break
    if other:
        return QueryDecision("outside_school", f"当前知识库仅覆盖{school}，未收录{other}的对应资料，无法据此回答。")
    if clarify and needs_context(query):
        return QueryDecision("needs_context", "请补充具体场景或所指的事项，例如涉及哪门课程、哪种成绩，或发生了什么情况，我再帮你查询。")
    return None
