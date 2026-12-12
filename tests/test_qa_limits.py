"""不调用真实模型，验证公网请求限制及取消后仍在后台执行的任务。"""
import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request
from api.qa_limits import QuestionRequestGuard, QuestionBodyLimitMiddleware
from api.rag_service import app, AskReq, AnswerReq, ask, get_answer
from service.session import SessionStore


class QuestionLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now=100.0
        self.guard=QuestionRequestGuard(requests_per_window=2,window_seconds=60,
                                        max_concurrent=1,clock=lambda:self.now)

    async def test_ip_rate_limit_has_retry_after_and_expires(self):
        for _ in range(2):await self.guard.run('a',lambda:'ok')
        with self.assertRaises(HTTPException) as raised:await self.guard.run('a',lambda:'unexpected')
        self.assertEqual(raised.exception.status_code,429)
        self.assertEqual(raised.exception.headers['Retry-After'],'60')
        await self.guard.run('b',lambda:'ok')
        self.now=160
        self.assertEqual(await self.guard.run('a',lambda:'ok'),'ok')

    async def test_concurrency_slot_survives_request_cancellation(self):
        loop=asyncio.get_running_loop()
        started=asyncio.Event(); release=threading.Event()
        def blocking():
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):raise AssertionError('worker not released')
            return 'done'
        task=asyncio.create_task(self.guard.run('a',blocking))
        try:
            await asyncio.wait_for(started.wait(),2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
            self.assertEqual(self.guard.active,1)
            self.assertEqual(len(self.guard.tasks),1)
            with self.assertRaises(HTTPException) as raised:await self.guard.run('b',lambda:'unexpected')
            self.assertEqual(raised.exception.status_code,503)
        finally:
            release.set()
            async def drained():
                while self.guard.active:await asyncio.sleep(0.001)
            await asyncio.wait_for(drained(),2)
        self.assertFalse(self.guard.tasks)
        self.assertEqual(await self.guard.run('b',lambda:'ok'),'ok')

    async def test_failure_releases_concurrency_slot(self):
        def fail():raise RuntimeError('offline simulated failure')
        with self.assertRaises(RuntimeError):await self.guard.run('a',fail)
        self.assertEqual(self.guard.active,0)
        self.assertEqual(await self.guard.run('b',lambda:'ok'),'ok')

    async def test_client_bucket_storage_is_bounded_and_expired_clients_are_removed(self):
        guard=QuestionRequestGuard(max_clients=1,clock=lambda:self.now)
        await guard.run('a',lambda:None)
        with self.assertRaises(HTTPException):await guard.run('b',lambda:None)
        self.assertEqual(len(guard.clients),1)
        self.now+=61
        await guard.run('b',lambda:None)
        self.assertEqual(set(guard.clients),{'b'})

    def request(self,headers=None):
        return Request({'type':'http','method':'POST','path':'/ask','client':('127.0.0.1',1234),
                        'headers':list((headers or {}).items()),'app':self.fake_app})

    def setup_service(self):
        svc=SimpleNamespace(settings=SimpleNamespace(llm_enabled=False),
                            answer=Mock(return_value={'answer':'ok','hits':[],'matched':False,
                                                      'generated':False,'generation_error':''}),
                            retrieve=Mock(return_value='ok'))
        self.fake_app=SimpleNamespace(state=SimpleNamespace(rag_service=svc,sessions=SessionStore(),
                                                          question_guard=self.guard))
        return svc

    async def test_both_api_routes_share_ip_limit_and_ignore_spoofed_forwarded_headers(self):
        svc=self.setup_service()
        await ask(AskReq(query='问题'),self.request())
        await get_answer(AnswerReq(query='问题'),self.request())
        with self.assertRaises(HTTPException) as raised:
            await ask(AskReq(query='问题'),self.request({b'x-forwarded-for':b'192.0.2.123'}))
        self.assertEqual(raised.exception.status_code,429)
        self.assertEqual(svc.answer.call_count,1)
        self.assertEqual(svc.retrieve.call_count,1)

    async def test_rejected_request_does_not_create_or_reset_chat_history(self):
        svc=self.setup_service()
        store=self.fake_app.state.sessions
        session=store.create();store.add_turn(session.session_id,'原问题','原回答')
        self.guard.acquire('other')
        with self.assertRaises(HTTPException):
            await ask(AskReq(query='新问题',keep_history=True),self.request())
        with self.assertRaises(HTTPException):
            await ask(AskReq(query='新问题',reset=True,session_id=session.session_id),self.request())
        self.assertEqual(store.count(),1)
        self.assertEqual(len(store.history(session.session_id)),1)
        svc.answer.assert_not_called()

    def test_input_length_limit_covers_both_api_models(self):
        for model in (AskReq,AnswerReq):
            self.assertEqual(len(model(query='问'*1000).query),1000)
            for query in ('','问'*1001):
                with self.assertRaises(ValidationError):model(query=query)

    async def test_asgi_routes_reject_oversized_query_before_calling_model(self):
        svc=self.setup_service()
        for path in ('/ask','/get_answer'):
            incoming=[{'type':'http.request','body':json.dumps({'query':'问'*1001}).encode(),'more_body':False}]
            messages=[]
            async def receive():return incoming.pop(0) if incoming else {'type':'http.disconnect'}
            async def send(message):messages.append(message)
            scope={'type':'http','asgi':{'version':'3.0'},'http_version':'1.1','method':'POST',
                   'path':path,'raw_path':path.encode(),'root_path':'','query_string':b'',
                   'scheme':'http','server':('localhost',8000),'client':('127.0.0.1',1234),
                   'headers':[(b'content-type',b'application/json')]}
            with patch.object(app.state,'rag_service',svc,create=True):
                await app(scope,receive,send)
            self.assertEqual(messages[0]['status'],422)
        svc.answer.assert_not_called();svc.retrieve.assert_not_called()

    async def test_body_limit_rejects_chunked_and_declared_oversize(self):
        for headers,chunks in [([(b'content-length',b'100')],[b'x']),([], [b'a'*6,b'b'*6])]:
            called=[];messages=[]
            incoming=[{'type':'http.request','body':chunk,'more_body':i<len(chunks)-1} for i,chunk in enumerate(chunks)]
            async def receive():return incoming.pop(0)
            async def send(message):messages.append(message)
            async def downstream(*args):called.append(True)
            middleware=QuestionBodyLimitMiddleware(downstream,max_bytes=10)
            await middleware({'type':'http','method':'POST','path':'/ask','headers':headers},receive,send)
            self.assertEqual(messages[0]['status'],413)
            self.assertFalse(called)
            if headers:self.assertEqual(len(incoming),1)

    async def test_body_limit_replays_valid_body_exactly(self):
        incoming=[{'type':'http.request','body':b'abc','more_body':True},
                  {'type':'http.request','body':b'def','more_body':False}]
        observed=[]
        async def receive():return incoming.pop(0) if incoming else {'type':'http.disconnect'}
        async def downstream(scope,replay,send):
            observed.append(await replay());observed.append(await replay())
        middleware=QuestionBodyLimitMiddleware(downstream,max_bytes=6)
        await middleware({'type':'http','method':'POST','path':'/ask','headers':[]},receive,None)
        self.assertEqual(observed,[{'type':'http.request','body':b'abcdef','more_body':False},
                                   {'type':'http.disconnect'}])


if __name__=='__main__':unittest.main()
