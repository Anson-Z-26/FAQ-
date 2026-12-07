"""课表响应的纯数据解析。学校日历决定当前学期与教学周，不按月份猜测。"""
import re
from datetime import date, datetime, timedelta, timezone


def rows_from(data, name, require_success=False):
    if not isinstance(data, dict) or data.get('code', '0') not in (0, '0'):
        raise ValueError('invalid_envelope')
    datas = data.get('datas')
    if not isinstance(datas, dict):
        raise ValueError('missing_datas')
    block = datas.get(name)
    if not isinstance(block, dict):
        raise ValueError('missing_block')
    ext = block.get('extParams', {})
    if not isinstance(ext, dict) or ext.get('code', None if require_success else 1) not in (1, '1'):
        raise ValueError('school_query_failed')
    rows = block.get('rows')
    if not isinstance(rows, list) or len(rows) > 2000 or any(not isinstance(row, dict) for row in rows):
        raise ValueError('invalid_rows')
    total = block.get('totalSize', -1)
    if isinstance(total, (int, float)) and total > len(rows):
        raise ValueError('truncated_rows')
    return rows


def semester_from(data):
    rows = rows_from(data, 'dqxnxq')
    term = rows[0].get('DM', '') if len(rows) == 1 else ''
    if not isinstance(term, str) or not re.fullmatch(r'\d{4}-\d{4}-[12]', term) or int(term[5:9]) != int(term[:4])+1:
        raise ValueError('invalid_semester')
    return term


def text(row, key):
    value = row.get(key)
    return str(value).strip()[:500] if value is not None else ''


def number(row, key, low, high):
    value = row.get(key)
    if isinstance(value, bool) or not re.fullmatch(r'\d{1,2}', str(value or '')):
        raise ValueError('invalid_period')
    result = int(value)
    if not low <= result <= high:
        raise ValueError('invalid_period')
    return result


def weeks_from(value):
    # SKZC 是按教学周排列的 0/1 字符串，保留首位零；绝不能当十进制数字或周次文字。
    if not isinstance(value, str) or not re.fullmatch(r'[01]{1,60}', value):
        raise ValueError('invalid_week_mask')
    return [index+1 for index, enabled in enumerate(value) if enabled == '1']


def course_from(row):
    if not text(row, 'KCM'):
        raise ValueError('missing_course')
    start, end = number(row, 'KSJC', 1, 30), number(row, 'JSJC', 1, 30)
    if start > end:
        raise ValueError('invalid_period_range')
    return {'course': text(row, 'KCM'), 'weekday': number(row, 'SKXQ', 1, 7),
            'start_period': start, 'end_period': end, 'location': text(row, 'JASMC') or text(row, 'SKDD'),
            'teacher': text(row, 'SKJS'), 'weeks': weeks_from(row.get('SKZC'))}


def school_date(value):
    if not isinstance(value, str):
        raise ValueError('missing_calendar_date')
    head = value.strip().split('T')[0].split(' ')[0]
    if re.fullmatch(r'\d{8}', head):
        return datetime.strptime(head, '%Y%m%d').date()
    return date.fromisoformat(head)


def calendar_from(data, course_rows, today=None):
    rows = rows_from(data, 'cxjcs')
    if len(rows) != 1:
        raise ValueError('invalid_calendar')
    row = rows[0]
    start = school_date(row.get('XQKSRQ'))
    # 同学校电子课表的按周展示方式，将学期起始日所在周的周一作为第 1 周起点。
    monday = start - timedelta(days=start.weekday())
    end = school_date(row['XQJSRQ']) if row.get('XQJSRQ') else None
    masks = [row.get('SKZC') for row in course_rows]
    active = [week for mask in masks for week in weeks_from(mask)]
    if end is not None:
        count = (end-monday).days//7+1
        source = 'calendar'
        if end < start or not 1 <= count <= 60 or (active and max(active) > count):
            raise ValueError('invalid_calendar_range')
    else:
        # 一些学校响应只返回开学日期。短位图保留完整周范围，长位图可能填充到 53/60 位。
        count = max([len(mask) for mask in masks if len(mask) <= 30] + active + [0])
        source = 'course_weeks'
        if not count:
            raise ValueError('missing_semester_length')
    today = today or datetime.now(timezone(timedelta(hours=8))).date()
    current = (today-monday).days//7+1
    return {'term_start': start.isoformat(), 'week_start': monday.isoformat(),
            'term_end': end.isoformat() if end else None, 'week_count': count,
            'week_count_source': source, 'current_week': current if 1 <= current <= count else None,
            'default_week': min(count, max(1, current)),
            'term_status': 'before' if current < 1 else 'after' if current > count else 'active'}


def changes_from(data):
    changes = []
    for row in rows_from(data, 'xsdkkc'):
        if not text(row, 'KCM') or text(row, 'TKLXDM') not in ('01', '02', '03'):
            raise ValueError('invalid_course_change')
        changes.append({'course': text(row, 'KCM'), 'kind': {'01':'调课', '02':'停课', '03':'补课'}[text(row, 'TKLXDM')],
                        'old_weeks': weeks_from(row['SKZC']) if row.get('SKZC') else [],
                        'new_weeks': weeks_from(row['XSKZC']) if row.get('XSKZC') else [],
                        **{key: text(row, source) for key, source in {
                            'old_weekday':'SKXQ', 'old_start':'KSJC', 'old_end':'JSJC', 'old_location':'JASMC',
                            'new_weekday':'XSKXQ', 'new_start':'XKSJC', 'new_end':'XJSJC', 'new_location':'XJASMC'}.items()}})
    return changes


def build_timetable(semester, calendar, courses, unarranged, changes, today=None):
    raw_courses = rows_from(courses, 'xskcb', require_success=True)
    items = [course_from(row) for row in raw_courses]
    pending = rows_from(unarranged, 'cxxsllsywpk')
    if any(not text(row, 'KCM') for row in pending):
        raise ValueError('missing_unarranged_course')
    return {'semester': semester, **calendar_from(calendar, raw_courses, today),
            'courses': sorted(items, key=lambda item: (item['weekday'], item['start_period'], item['course'])),
            'unarranged': [{'course':text(row,'KCM'), 'teacher':text(row,'SKJS')} for row in pending],
            'changes': changes_from(changes), 'source': '西安电子科技大学网上办事大厅'}
