"""适用范围、追问、关键词补召回、精排材料及生成入口的离线回归。"""
import sys
import asyncio
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from service import ChatLLM, NoopLLM, NoopReranker, RAGService, SessionStore, Settings, VectorIndex
from service.lexical import LexicalIndex
from service.query_policy import check_query
from service.rerank import DashScopeReranker, RerankAccessError, RerankUnavailableError, Reranker


class QueryQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = replace(Settings.from_env(), recall_k=20, query_policy_enabled=True,
                          lexical_enabled=True, rerank_include_aliases=True)

    def test_explicit_foreign_school(self):
        for query in ["北京大学学生宿舍电费", "西安邮电大学什么时候选课", "北大宿舍", "天津大学选课", "北京大学和西电电费一样吗", "PKU宿舍电费"]:
            with self.subTest(query=query):
                self.assertEqual(check_query(query, self.cfg).reason, "outside_school")

    def test_academic_terms_and_own_school_are_allowed(self):
        for query in ["西安电子科技大学宿舍电费", "西电何时选课", "XDU图书馆开放时间", "大学英语和体育课怎么选", "高级大学英语怎么选", "本科大学英语怎么选", "怎么选大学物理", "咱们大学什么时候选课", "我的大学英语挂了怎么办", "国家大学生创新创业项目学分", "所在学院批准缓考吗", "这个学期什么时候选课"]:
            with self.subTest(query=query):
                self.assertIsNone(check_query(query, self.cfg))

    def test_custom_school_configuration(self):
        cfg=replace(self.cfg, knowledge_school="北京大学", school_aliases=("北大","PKU"))
        self.assertIsNone(check_query("北京大学何时选课",cfg))
        self.assertEqual(check_query("西安电子科技大学何时选课",cfg).reason,"outside_school")

    def make_service(self, llm=None, embed_fn=None):
        docs=[{"id":"laundry","question":"宿舍洗衣服务","answer":"竹园使用智慧笑联，海棠使用U净。", "aliases":["会被记过吗","宿舍洗衣APP怎么用"]}]
        idx=VectorIndex(2);idx.add(np.array([[1.,0.]],dtype=np.float32))
        return RAGService(docs,idx,settings=self.cfg,llm=llm or NoopLLM(),
                          reranker=NoopReranker(),embed_fn=embed_fn or (lambda *a,**kw:np.array([0.,1.],dtype=np.float32)))

    def test_answer_sources_survive_retrieval_and_api_serialization(self):
        from starlette.requests import Request
        from api.rag_service import AskReq, ask, ui_config
        svc = self.make_service()
        doc = svc.knowledge_by_id['laundry']
        doc.update(source='校园生活手册', updated='2026-12-01',
                   url='https://example.invalid/guide', school='西安电子科技大学')
        request = Request({'type': 'http', 'app': SimpleNamespace(
            state=SimpleNamespace(rag_service=svc, sessions=SessionStore()))})
        payload = asyncio.run(ask(AskReq(query='智慧笑联怎么用', generate=False), request))
        self.assertTrue(payload['matched'])
        hit = payload['hits'][0]
        self.assertEqual(hit['document_source'], doc['source'])
        self.assertEqual(hit['updated'], doc['updated'])
        self.assertEqual(hit['url'], doc['url'])
        self.assertEqual(hit['school'], doc['school'])
        self.assertEqual(asyncio.run(ui_config(request))['school'], svc.settings.knowledge_school)

    def test_scope_and_clarification_skip_external_calls(self):
        def fail(*a,**kw): raise AssertionError("必须在embedding调用前拦截")
        svc=self.make_service(embed_fn=fail)
        for query,reason in [("北大宿舍电费","outside_school"),("会被记过吗","needs_context"),("哪个用于排名","needs_context")]:
            for generate in (False,True):
                result=svc.answer(query,generate=generate)
                self.assertEqual(result["decision_reason"],reason)
                self.assertFalse(result["generated"])
                self.assertFalse(result["matched"])
                self.assertTrue(result["answer"])
            self.assertEqual(svc.search(query),[])
            self.assertTrue(svc.retrieve(query))

    def test_context_can_resolve_ambiguity(self):
        class Rewriter(NoopLLM):
            def rewrite_query(self,q,history): return "宿舍洗衣APP怎么用"
        svc=self.make_service(llm=Rewriter())
        result=svc.answer("它怎么用",[{"question":"宿舍洗衣APP","answer":"请问怎么操作？"}],generate=False)
        self.assertTrue(result["matched"])
        self.assertTrue(result["rewritten"])

    def test_foreign_school_cannot_be_erased_by_rewrite(self):
        class BadRewriter(NoopLLM):
            def rewrite_query(self,q,history): raise AssertionError("显式外校不应调用改写")
        result=self.make_service(llm=BadRewriter()).answer("北大电费",[{"question":"西电电费","answer":"0.5元"}])
        self.assertEqual(result["decision_reason"],"outside_school")

    def test_followup_keeps_school_until_user_switches(self):
        history=[{"question":"北京大学电费", "answer":"当前知识库仅覆盖西安电子科技大学"}]
        svc=self.make_service()
        result=svc.answer("那每度多少钱", history)
        self.assertEqual(result["decision_reason"],"outside_school")
        switched=svc.answer("西电的洗衣APP怎么用",history,generate=False)
        self.assertTrue(switched["matched"])

    def test_api_modes_and_legacy_endpoint_return_policy_message(self):
        from starlette.requests import Request
        from api.rag_service import AskReq, AnswerReq, ask, get_answer
        svc=self.make_service()
        request=Request({"type":"http","app":SimpleNamespace(state=SimpleNamespace(rag_service=svc,sessions=SessionStore()))})
        async def verify():
            for generate in (False, True):
                payload=await ask(AskReq(query="北京大学电费",generate=generate,keep_history=True),request)
                self.assertFalse(payload["matched"])
                self.assertEqual(payload["decision_reason"],"outside_school")
                self.assertIn("仅覆盖",payload["answer"])
                self.assertTrue(payload["session_id"])
            clarification=await ask(AskReq(query="会被记过吗",generate=False),request)
            self.assertTrue(clarification["clarification_required"])
            legacy=await get_answer(AnswerReq(query="北大电费"),request)
            self.assertIn("仅覆盖",legacy["answer"])
        asyncio.run(verify())

    def test_lexical_recovers_app_names_without_vector_match(self):
        svc=self.make_service()
        hits=svc.candidates("U净和智慧笑联怎么选")
        self.assertEqual([h["entry_id"] for h in hits],["laundry"])
        self.assertEqual(hits[0]["source"],"lexical")
        self.assertEqual(hits[0]["score"],0)
        self.assertGreater(hits[0]["lexical_score"],0)
        self.assertEqual(svc.candidates("火星种植作物"),[])

    def test_no_aliases_is_supported(self):
        idx=LexicalIndex([{"id":"x","question":"宿舍洗衣服务","answer":"使用U净","aliases":None}])
        self.assertEqual(idx.search("U净")[0]["entry_id"],"x")

    def test_keyword_rescue_does_not_displace_vector_candidates(self):
        docs=[{"id":"v1","question":"课程成绩","answer":"成绩记录"},
              {"id":"v2","question":"学分审核","answer":"学院审核"},
              {"id":"lex","question":"洗衣服务","answer":"使用智慧笑联"}]
        index=VectorIndex(2);index.add(np.array([[1.,0.],[1.,0.],[0.,1.]],dtype=np.float32))
        svc=RAGService(docs,index,settings=replace(self.cfg,recall_k=2),
                       embed_fn=lambda *a,**kw:np.array([1.,0.],dtype=np.float32),
                       question_row_ids=['v1','v2','lex'],reranker=NoopReranker())
        candidates=svc.candidates('智慧笑联')
        self.assertEqual({c['entry_id'] for c in candidates},{'v1','v2','lex'})

    def test_ambiguous_alias_is_not_fed_to_reranker(self):
        svc=self.make_service()
        document=svc._rerank_document({"entry_id":"laundry"})
        self.assertIn("宿舍洗衣APP怎么用",document)
        self.assertNotIn("会被记过吗",document)

    def test_generator_itself_also_rejects_foreign_school(self):
        llm=ChatLLM(self.cfg)
        llm._chat=lambda *a,**kw: self.fail("不应调用大模型")
        text=llm.generate("北京大学电费多少",[{"question":"电费","answer":"每度0.5元"}])
        self.assertIn("仅覆盖",text)
        self.assertNotIn("0.5",text)

    def test_quota_failure_does_not_generate_unranked_answer(self):
        import requests
        response=requests.Response();response.status_code=403
        response.url='https://example.invalid/reranks'
        svc=self.make_service()
        svc.reranker=DashScopeReranker(self.cfg)
        with patch('service.rerank.requests.post',return_value=response):
            with self.assertRaises(RerankAccessError):
                svc.answer('智慧笑联怎么用')

    def test_rerank_timeout_never_turns_lexical_only_candidates_into_verified_hits(self):
        class Unavailable(Reranker):
            def rerank(self,*args,**kwargs):raise RuntimeError('upstream timeout')
        svc=self.make_service();svc.reranker=Unavailable()
        self.assertEqual(svc.candidates('宿舍洗衣APP怎么用')[0]['score'],0)
        with patch.object(svc.llm,'generate') as generate:
            with self.assertRaises(RerankUnavailableError):svc.answer('宿舍洗衣APP怎么用')
            generate.assert_not_called()

    def test_invalid_rerank_results_fail_closed(self):
        valid={'index':0,'relevance_score':0.9}
        bad=[None,[],{},[None],[valid,valid],
             [{'index':True,'relevance_score':0.9}],
             [{'index':-1,'relevance_score':0.9}],
             [{'index':1,'relevance_score':0.9}],
             [{'index':'0','relevance_score':0.9}],
             [{'index':0,'relevance_score':'0.9'}],
             [{'index':0,'relevance_score':float('nan')}],
             [{'index':0,'relevance_score':float('inf')}],
             [{'index':0,'relevance_score':1.1}]]
        for results in bad:
            with self.subTest(results=results):
                response=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'results':results})
                with patch('service.rerank.requests.post',return_value=response):
                    with self.assertRaises(RerankUnavailableError):
                        DashScopeReranker(self.cfg).rerank('问题',['材料'],1)

    def test_enabled_rerank_without_key_is_not_silently_disabled(self):
        with self.assertRaises(RerankAccessError):Reranker.from_config(replace(self.cfg,rerank_enabled=True,api_key=''))

    def test_api_reports_quota_failure_as_upstream_error(self):
        from fastapi import HTTPException
        from starlette.requests import Request
        from api.rag_service import AskReq,ask
        class Denied(NoopReranker):
            def rerank(self,*a,**kw):raise RerankAccessError('精排服务暂不可用（HTTP 403）')
        svc=self.make_service();svc.reranker=Denied()
        request=Request({'type':'http','app':SimpleNamespace(state=SimpleNamespace(rag_service=svc,sessions=SessionStore()))})
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(ask(AskReq(query='智慧笑联怎么用'),request))
        self.assertEqual(raised.exception.status_code,502)


if __name__ == "__main__":
    unittest.main()
