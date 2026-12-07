"""离线对比向量/混合候选召回，复用eval_quality保存的新问法向量。

不调用embedding、精排或生成API。FAQ_EVAL_OUTPUT指定同一知识库评测目录。
候选召回不是最终Recall@5；追问单独统计，不据此修改目标ID标注。
"""
import copy
import json
from collections import defaultdict
from dataclasses import replace

import numpy as np
from eval_quality import OUTPUT, NOVEL, NOISE
from service import Settings, RAGService, VectorIndex, NoopReranker, NoopLLM, knowledge_aliases
from service.query_policy import check_query


def main():
    cfg=Settings.from_env()
    svc=RAGService.from_config(cfg,reranker=NoopReranker(),llm=NoopLLM())
    qvec=svc.question_index.index.reconstruct_n(0,len(svc.question_index))
    fresh=np.load(OUTPUT/'fresh_vectors.npy')
    assert fresh.shape==(len(NOVEL)+len(NOISE),cfg.embedding_dim)
    texts,owners,keep,held,cases=[],[],[],[],[]
    for doc in svc.knowledge_list:
        for j,text in enumerate([doc['question']]+knowledge_aliases(doc)):
            i=len(texts);texts.append(text);owners.append(doc['id'])
            cases.append((text,[doc['id']],'direct' if j==0 else 'alias',qvec[i]))
            (keep if j<=2 else held).append(i)
    training={texts[i] for i in keep}
    cases += [(texts[i],[owners[i]],'heldout',qvec[i]) for i in held if texts[i] not in training]
    cases += [(q,e,'novel',fresh[i]) for i,(q,e) in enumerate(NOVEL)]
    cases += [(q,[],'noise',fresh[len(NOVEL)+i]) for i,q in enumerate(NOISE)]
    held_docs=[dict(d,aliases=knowledge_aliases(d)[:2]) for d in svc.knowledge_list]
    hindex=VectorIndex(cfg.embedding_dim);hindex.add(qvec[keep].copy())
    report=[]
    for name,k,lexical,policy in [('before',10,False,False),('vector20',20,False,False),('hybrid20',20,True,False),('current',20,True,True)]:
        settings=replace(cfg,recall_k=k,lexical_enabled=lexical,query_policy_enabled=policy)
        base=RAGService(svc.knowledge_list,svc.question_index,svc.answer_index,settings=settings,
                        reranker=NoopReranker(),llm=NoopLLM(),question_row_ids=svc.question_row_ids,answer_row_ids=svc.answer_row_ids)
        held_svc=RAGService(held_docs,hindex,svc.answer_index,settings=settings,
                            reranker=NoopReranker(),llm=NoopLLM(),question_row_ids=[owners[i] for i in keep],answer_row_ids=svc.answer_row_ids)
        groups=defaultdict(list);misses=[]
        for q,expected,group,vec in cases:
            local=copy.copy(held_svc if group=='heldout' else base)
            local.embed_fn=lambda *a,**kw:vec.copy()
            ids=[c['entry_id'] for c in local.candidates(q)]
            decision=check_query(q,settings)
            found=any(e in ids for e in expected)
            groups[group].append({'recalled':found,'clarified':bool(decision and decision.clarification_required)})
            if expected and not found:misses.append({'query':q,'expected':expected,'group':group,'decision':decision.reason if decision else ''})
        report.append({'name':name,'recall_k':k,'lexical':lexical,'policy':policy,
                       'groups':{g:{'n':len(v),'recalled':sum(x['recalled'] for x in v),'clarified':sum(x['clarified'] for x in v)} for g,v in groups.items()},
                       'misses':misses})
    (OUTPUT/'candidate_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in report:print(json.dumps({k:v for k,v in row.items() if k!='misses'},ensure_ascii=False))


if __name__=='__main__':main()
