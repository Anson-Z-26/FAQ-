"""整学期课表与教学周解析；全部使用合成响应，不访问学校或模型。"""
import asyncio
import copy
import json
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_campus as fixtures
from test_campus import AUTH, COURSE_ENTRY, COURSE_QUERY, EhallClient, FakeHTTP, response
from service.ehall import COURSE_ROOT, CampusError
from service.timetable import build_timetable, calendar_from, semester_from, rows_from, weeks_from
from api import campus


def envelope(name, rows, code=1):
    return {'code':'0', 'datas':{name:{'rows':rows,'extParams':{'code':code}}}}


SEMESTER = envelope('dqxnxq', [{'DM':'2026-2027-1'}])
CALENDAR = envelope('cxjcs', [{'XQKSRQ':'2026-08-31 00:00:00','XQJSRQ':'2027-01-17'}])
COURSE_ROW = {'KCM':'测试课程','KCH':'test-course','SKXQ':1,'KSJC':3,'JSJC':4,'JASMC':'测试教室',
              'SKJS':'测试教师','SKZC':'10' * 10,'XH':'PRIVATE-STUDENT'}
COURSES = envelope('xskcb',[COURSE_ROW])
PENDING = envelope('cxxsllsywpk',[{'KCM':'未排时间测试课程','SKJS':'测试教师'}])
CHANGES = envelope('xsdkkc',[])


def replies():
    return [response(COURSE_ROOT+'*default/index.do'),
            response(COURSE_ROOT+'modules/jshkcb/dqxnxq.do',SEMESTER),
            response(COURSE_ROOT+'modules/jshkcb/cxjcs.do',CALENDAR),
            response(COURSE_QUERY,COURSES),
            response(COURSE_ROOT+'modules/xskcb/cxxsllsywpk.do',PENDING),
            response(COURSE_ROOT+'modules/xskcb/xsdkkc.do',CHANGES)]


class TimetableTests(unittest.TestCase):
    def test_full_school_application_referer_is_retained_without_exposing_it(self):
        items=replies()
        items[0]=response(COURSE_ROOT+'*default/index.do?amp_sec_version_=1&gid_=SYNTHETIC')
        http=FakeHTTP(items);client=EhallClient(http);client.authenticated=True
        result=client.schedule()
        self.assertTrue(all(call[2]['headers']['Referer']==items[0].url for call in http.calls[1:]))
        self.assertNotIn('SYNTHETIC',json.dumps(result))

    def build(self, **overrides):
        args = {'semester':'2026-2027-1', 'calendar':CALENDAR, 'courses':COURSES,
                'unarranged':PENDING,'changes':CHANGES,'today':date(2026,12,5)}
        return build_timetable(**{**args,**overrides})

    def test_current_semester_comes_from_school_not_calendar_month(self):
        self.assertEqual(semester_from(SEMESTER),'2026-2027-1')
        for data in [envelope('dqxnxq',[{'DM':'2026-2030-1'}]),envelope('dqxnxq',[]),{}, {'datas':[]}]:
            with self.assertRaises(ValueError): semester_from(data)

    def test_default_week_uses_school_start_and_shanghai_date(self):
        data = self.build()
        self.assertEqual(data['current_week'],14)
        self.assertEqual(data['default_week'],14)
        self.assertEqual(data['week_count'],20)
        self.assertEqual(data['week_start'],'2026-08-31')
        self.assertEqual(data['courses'][0]['weeks'],list(range(1,21,2)))
        self.assertNotIn('PRIVATE-STUDENT',json.dumps(data))

    def test_week_changes_on_monday_not_sunday(self):
        self.assertEqual(self.build(today=date(2026,9,6))['current_week'],1)
        self.assertEqual(self.build(today=date(2026,9,7))['current_week'],2)
        self.assertEqual(self.build(today=date(2027,1,1))['current_week'],18)

    def test_pre_term_and_vacation_are_not_fake_current_week(self):
        before = self.build(today=date(2026,8,15))
        after = self.build(today=date(2027,2,1))
        self.assertEqual((before['current_week'],before['default_week'],before['term_status']),(None,1,'before'))
        self.assertEqual((after['current_week'],after['default_week'],after['term_status']),(None,20,'after'))

    def test_binary_mask_preserves_leading_zero_and_never_parses_decimal(self):
        self.assertEqual(weeks_from('01001'),[2,5])
        for value in [101,'1-16周', '', '0'*61, None]:
            with self.assertRaises(ValueError): weeks_from(value)

    def test_long_padded_bitmask_does_not_create_sixty_teaching_weeks(self):
        row={**COURSE_ROW,'SKZC':'1'*18+'0'*42}
        data=self.build(calendar=envelope('cxjcs',[{'XQKSRQ':'2026-08-31'}]),courses=envelope('xskcb',[row]))
        self.assertEqual(data['week_count'],18)
        self.assertEqual(data['week_count_source'],'course_weeks')

    def test_empty_courses_require_real_calendar_and_keep_all_weeks(self):
        data=self.build(courses=envelope('xskcb',[]))
        self.assertEqual(data['courses'],[])
        self.assertEqual(data['week_count'],20)
        with self.assertRaises(ValueError):
            self.build(calendar=envelope('cxjcs',[{'XQKSRQ':'2026-08-31'}]),courses=envelope('xskcb',[]))

    def test_partial_or_failed_queries_never_become_no_courses(self):
        partial=envelope('xskcb',[COURSE_ROW]);partial['datas']['xskcb']['totalSize']=100
        for data in [partial,envelope('xskcb',[],code=-1),{'datas':{'xskcb':{'rows':[]}}}]:
            with self.assertRaises(ValueError): self.build(courses=data)

    def test_change_rows_expose_only_selected_schedule_fields(self):
        change={'KCM':'测试课程','TKLXDM':'02','SKZC':'0'*13+'1'+'0'*6,'XH':'PRIVATE-STUDENT',
                'SKXQ':1,'KSJC':3,'JSJC':4,'JASMC':'测试教室'}
        data=self.build(changes=envelope('xsdkkc',[change]))
        self.assertEqual(data['changes'][0]['old_weeks'],[14])
        self.assertEqual(data['changes'][0]['kind'],'停课')
        self.assertNotIn('PRIVATE-STUDENT',json.dumps(data))

    def test_app_activation_precedes_current_semester_and_full_term_query(self):
        http=FakeHTTP(replies());client=EhallClient(http);client.authenticated=True
        data=client.schedule()
        self.assertEqual(http.calls[0][1],COURSE_ENTRY)
        self.assertEqual(http.calls[1][1],COURSE_ROOT+'modules/jshkcb/dqxnxq.do')
        self.assertEqual(http.calls[2][2]['data'],{'XN':'2026-2027','XQ':'1'})
        self.assertEqual(http.calls[3][2]['data'],{'XNXQDM':'2026-2027-1'})
        self.assertEqual(data['semester'],'2026-2027-1')
        self.assertNotIn('SKZC',http.calls[3][2]['data'])

    def test_cache_is_private_and_refresh_reads_school_again(self):
        http=FakeHTTP(replies()+replies());client=EhallClient(http);client.authenticated=True
        client.schedule();client.schedule();self.assertEqual(len(http.calls),6)
        client.schedule(True);self.assertEqual(len(http.calls),12)
        self.assertIsNone(EhallClient(FakeHTTP()).schedule_cache)
        client.close();self.assertIsNone(client.schedule_cache)

    def test_application_403_is_diagnostic_without_logging_cookie_or_query(self):
        http=FakeHTTP([response(COURSE_ENTRY,status=403),
                       response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':True}),
                       response(COURSE_ENTRY,status=403)])
        client=EhallClient(http);client.authenticated=True
        with self.assertLogs('service.ehall',level='WARNING') as logs:
            with self.assertRaises(CampusError) as raised:client.schedule()
        self.assertEqual(raised.exception.code,'schedule_access_denied')
        self.assertIn('http_status=403',''.join(logs.output))
        self.assertNotIn('appId',''.join(logs.output))
        self.assertEqual(len(http.calls),3)
        self.assertTrue(client.authenticated)
        self.assertIsNone(client.schedule_cache)

    def test_semester_403_revalidates_portal_and_reenters_application_once(self):
        http=FakeHTTP([response(COURSE_ROOT+'*default/index.do'),
                       response(COURSE_ROOT+'modules/jshkcb/dqxnxq.do',status=403),
                       response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':True})]+replies())
        client=EhallClient(http);client.authenticated=True
        result=client.schedule()
        self.assertEqual(result['semester'],'2026-2027-1')
        self.assertEqual([call[1] for call in http.calls].count(COURSE_ENTRY),2)
        self.assertIs(result,client.schedule())
        self.assertEqual(len(http.calls),9)

    def test_expired_portal_during_recovery_requires_login_without_retrying_password(self):
        http=FakeHTTP([response(COURSE_ENTRY,status=403),
                       response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':False})])
        client=EhallClient(http);client.authenticated=True
        with self.assertRaises(CampusError) as raised:client.schedule()
        self.assertEqual(raised.exception.code,'login_expired')
        self.assertFalse(client.authenticated)
        self.assertEqual(len(http.calls),2)
        self.assertTrue(all(call[0]=='GET' for call in http.calls))

    def test_recovery_returns_school_extra_verification_without_sending_codes(self):
        from test_reauth import page
        for items in [[response(COURSE_ENTRY,status=403),page('4')],
                      [response(COURSE_ENTRY,status=403),
                       response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':True}),page('4')]]:
            with self.subTest(requests=len(items)):
                client=EhallClient(FakeHTTP(items));client.authenticated=True
                self.assertEqual(client.schedule()['state'],'reauth_required')
                self.assertIsNone(client.schedule_cache)
                self.assertTrue(all(call[0]=='GET' for call in client.http.calls))

    def test_other_school_errors_are_not_retried(self):
        http=FakeHTTP([response(COURSE_ENTRY,status=500)])
        client=EhallClient(http);client.authenticated=True
        with self.assertRaises(CampusError) as raised:client.schedule()
        self.assertEqual(raised.exception.code,'schedule_http_error')
        self.assertEqual(len(http.calls),1)

    def test_second_denial_is_not_cached_or_retried_again(self):
        http=FakeHTTP([response(COURSE_ENTRY,status=403),
                       response('https://ehall.xidian.edu.cn/jsonp/userInfo.json',{'hasLogin':True}),
                       response(COURSE_ROOT+'*default/index.do'),
                       response(COURSE_ROOT+'modules/jshkcb/dqxnxq.do',status=401)])
        client=EhallClient(http);client.authenticated=True
        client.schedule_cache={'stale':True};client.schedule_cached_at=0
        with self.assertRaises(CampusError) as raised:client.schedule(True)
        self.assertEqual(raised.exception.code,'schedule_access_denied')
        self.assertIn('门户登录有效',str(raised.exception))
        self.assertIsNone(client.schedule_cache)
        self.assertEqual(client.course_referer,'')
        self.assertEqual(len(http.calls),4)

    def test_failed_read_does_not_discard_login_and_does_not_cache_failure(self):
        http=FakeHTTP([response(COURSE_ROOT+'*default/index.do'),response(COURSE_ROOT+'modules/jshkcb/dqxnxq.do',{})])
        client=EhallClient(http);client.authenticated=True
        with self.assertRaises(CampusError):client.schedule()
        self.assertTrue(client.authenticated);self.assertIsNone(client.schedule_cache)


class TimetableAPITests(unittest.TestCase):
    setUp=fixtures.APITests.setUp
    tearDown=fixtures.APITests.tearDown
    request=fixtures.APITests.request

    def test_no_user_input_is_needed_and_other_student_filter_is_rejected(self):
        client=self.store.get(self.sid)
        with patch.object(client,'schedule',return_value={'semester':'2026-2027-1','courses':[]}) as query:
            result=asyncio.run(campus.schedule(self.request()))
            self.assertEqual(result.status_code,200);query.assert_called_once_with(False)
        for query_string in ['semester=2026-2027-1&week=14','XH=other-student','refresh=invalid']:
            self.assertEqual(asyncio.run(campus.schedule(self.request(query=query_string))).status_code,400)


if __name__ == '__main__':unittest.main()
