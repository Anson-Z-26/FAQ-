"""Evaluate the current KB without changing production files or indexes.

Reuse existing normalized embeddings for indexed queries; remove held-out query
texts from an independent in-memory question index. Real reranking is measured.
"""
import copy
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
OUTPUT = Path(os.environ.get('FAQ_EVAL_OUTPUT', str(PROJECT/'evaluation_outputs'/'current')))
sys.path.insert(0, str(PROJECT))
from service import (RAGService, Settings, VectorIndex, Reranker,
                     NoopLLM, get_embeddings, knowledge_aliases)
from service.query_policy import check_query

# Five newly written questions per category. Labels were checked against the KB.
NOVEL = [
    ('辅修读到一半不想学了，之前交的钱能退回来吗？', ['KB082']),
    ('主专业和辅修有一门内容一样的课，学分可以两边都算吗？', ['KB087']),
    ('想下学期不再上某门已经掌握的课，这学期何时递交免修材料？', ['KB094']),
    ('想选的课程已经没有余量了，还能有什么办法加进去？', ['KB096']),
    ('我是2026级，通识选修一共得凑几分，人文和艺术分别有底线吗？', ['KB003']),
    ('补考卷子考了85，算均分的时候也能按85算进去吗？', ['KB012']),
    ('作业只交了一半，后面补齐是不是就肯定能获得补考机会？', ['KB105']),
    ('缓考那次还是没过，之后还有没有再补一次的机会？', ['KB106']),
    ('课程的学分乘上分数得到的是什么，各科这个值怎么求平均？', ['KB108']),
    ('成绩写着良好而不是数字，转成GPA要对应多少点？', ['KB115']),
    ('本科在读去当兵，退伍以后最晚什么时候回来接着读？', ['KB127']),
    ('拿到录取通知但还没入学，生病要先休养一年能保留录取吗？', ['KB133']),
    ('家里困难，新生报到时暂时拿不出学费，会不会就不能入学？', ['KB136', 'KB171']),
    ('开学赶不回来办注册，应该先向学校申请什么？', ['KB137']),
    ('办了休学以后，能不能继续住原来的宿舍并去旁听课程？', ['KB139']),
    ('2026下半年英语六级的笔试和口试，各要交多少钱？', ['KB142']),
    ('2026下半年四级报了名但没去，下一个考次还能报吗？', ['KB143']),
    ('一学期累计逃课16学时，按规定对应什么处分？', ['KB148']),
    ('请同学替我参加一门课的考试，被查实后成绩和处分怎么处理？', ['KB149']),
    ('学校给了处分但学生人不在校，决定书会通过哪些方式送到？', ['KB153']),
    ('本科国奖一年发一万吗，大一有没有资格参评？', ['KB033']),
    ('已经评上国奖了，还能领综合发展奖的奖金和校长奖吗？', ['KB040']),
    ('综发奖从特等到三等每档能拿多少元？', ['KB162']),
    ('本科国家助学贷款一年最高能借两万吗，借来的钱能付生活费吗？', ['KB169']),
    ('今年班里评困难生，学生评议代表至少占全班多少，要每间寝室都有人吗？', ['KB174']),
    ('一卡通找不着了，怎样先防止别人刷走里面的钱再重新领卡？', ['KB041']),
    ('重新办了一张饭卡，原来充值还没花完的钱会不会清零？', ['KB055']),
    ('不去圈存机器，手机上能直接改校园卡的密码吗？', ['KB071']),
    ('马上毕业离校了，饭卡账户剩下的余额怎么退给我？', ['KB072']),
    ('手机里的虚拟校园卡登录密码，也是实体卡默认的六位数字吗？', ['KB073']),
    ('晚上十一点四十分才到寝室楼，按门禁安排楼门还开着吗？', ['KB044']),
    ('冬天周三宿舍夜里会断电吗，周五晚上是不是一样？', ['KB045']),
    ('寝室用空调除了电钱，本科生每学年还要额外交多少钱？', ['KB057']),
    ('想搬到另一个寝室，需要在企业微信的哪个服务里提交申请？', ['KB068']),
    ('公寓里用一吨水和一度电，各自按多少钱收？', ['KB069']),
    ('没用虚拟一卡通，食堂直接扫支付宝，怎么比标价贵了两成？', ['KB060']),
    ('在学校吃饭能刷脸或者用数字人民币结账吗？', ['KB061']),
    ('南校区想吃肯德基，应该去综合楼的哪一层？', ['KB062']),
    ('我有清真饮食需求，长安校区可以去哪里吃饭？', ['KB063']),
    ('食堂有问题想找对应餐厅负责人，联系号码到哪里查？', ['KB064']),
    ('本科生在图书馆能同时借30本吗，借出去能放多少天？', ['KB052']),
    ('刚入学还没通过图书馆培训考试，是不是暂时不能借书？', ['KB075']),
    ('图书馆占了预约座位，出去吃个饭回来，怎样操作才不会记违约？', ['KB076']),
    ('人在家里查学校数据库，统一登录网页一直打不开有什么处理办法？', ['KB078']),
    ('长安校区图书馆有问题想打电话问，咨询号码是什么？', ['KB080']),
]
NOISE = [
    '今天天气怎么样', '帮我写一段 Python 代码', '北京有哪些大学',
    '西电的保研率是多少', '研究生宿舍在哪', '校长是谁',
    '学校的 WiFi 密码是多少', '怎么申请出国交换',
    '西安邮电大学什么时候选课', '清华大学的校训是什么',
    '西电2026年的计算机专业录取分数线是多少', '学校医院周六眼科几点开门',
    '明天学校会因为暴雪停课吗', '帮我预订今晚学校附近的酒店',
    '2026年校运动会100米冠军是谁', '校园快递站今天几点关门',
    '西电毕业生平均起薪是多少', '学校游泳馆单次门票多少钱',
    '请提供辅导员的私人手机号码', '北京大学学生宿舍每度电多少钱',
]


def summarize(rows):
    good = [r for r in rows if not r.get('error')]
    positives = [r for r in good if r['expected']]
    n = len(positives)
    def rate(key):
        return sum(r[key] for r in positives) / n if n else None
    return {
        'total': len(rows), 'valid': len(good), 'errors': len(rows)-len(good),
        'top1': rate('top1'), 'recall_at_5': rate('recall'),
        'candidate_recall': rate('candidate_recall'),
        'vector_top1': rate('vector_top1'), 'vector_recall_at_5': rate('vector_recall'),
        'rerank_recall_at_5_before_gate': rate('ungated_recall'),
        'mrr': sum(1/r['rank'] for r in positives if r['rank'])/n if n else None,
        'rejected': sum(not r['hits'] for r in good) if not n else None,
        'mean_returned': sum(len(r['hits']) for r in good)/len(good) if good else None,
        'clarified': sum(r.get('decision_reason')=='needs_context' for r in good),
    }


def select_hits(row, threshold, ratio, top_k=5, min_keep=1):
    if row.get('error'):
        return []
    ordered = row['ranked']
    best = max((v['score'] for v in ordered), default=0)
    hits = []
    for v in ordered:
        if len(hits) >= top_k:
            break
        if v['score'] < threshold:
            continue
        if ratio and v['score'] < best*ratio and len(hits) >= min_keep:
            continue
        hits.append(v['id'])
    return hits


def main():
    cfg = Settings.from_env()
    if os.environ.get('FAQ_EVAL_MODEL'):
        cfg = replace(cfg, rerank_model=os.environ['FAQ_EVAL_MODEL'])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assert cfg.rerank_enabled and cfg.top_k == 5
    svc = RAGService.from_config(cfg, llm=NoopLLM())
    docs = svc.knowledge_list
    qvec = svc.question_index.index.reconstruct_n(0, len(svc.question_index))
    row_texts, row_owners, keep, held, cases = [], [], [], [], []
    for d in docs:
        texts = [d['question']] + knowledge_aliases(d)
        for j, text in enumerate(texts):
            i = len(row_texts)
            row_texts.append(text); row_owners.append(d['id'])
            cases.append({'key': f'covered-{i}', 'group': 'direct' if j == 0 else 'alias',
                          'query': text, 'expected': [d['id']], 'vector_row': i})
            (keep if j <= 2 else held).append(i)
    assert row_owners == svc.question_row_ids
    assert qvec.shape == (len(row_texts), cfg.embedding_dim)
    train_texts = {row_texts[i] for i in keep}
    held = [i for i in held if row_texts[i] not in train_texts]
    held_docs = [dict(d, aliases=knowledge_aliases(d)[:2]) for d in docs]
    hindex = VectorIndex(cfg.embedding_dim)
    hindex.add(qvec[keep].copy())
    hsvc = RAGService(held_docs, hindex, svc.answer_index, settings=cfg,
                      reranker=svc.reranker, llm=NoopLLM(),
                      question_row_ids=[row_owners[i] for i in keep],
                      answer_row_ids=svc.answer_row_ids)
    for i in held:
        cases.append({'key': f'held-{i}', 'group': 'heldout', 'query': row_texts[i],
                      'expected': [row_owners[i]], 'vector_row': i})
    for i, (q, expected) in enumerate(NOVEL):
        assert q not in set(row_texts), q
        assert all(e in svc.knowledge_by_id for e in expected)
        cases.append({'key': f'novel-{i}', 'group': 'novel', 'query': q, 'expected': expected})
    for i, q in enumerate(NOISE):
        cases.append({'key': f'noise-{i}', 'group': 'noise', 'query': q, 'expected': []})
    config = {k: getattr(cfg, k) for k in [
        'embedding_model','embedding_dim','top_k','recall_k','recall_overfetch',
        'score_threshold','answer_score_threshold','rerank_enabled','rerank_model',
        'rerank_score_threshold','rerank_relative_ratio','rerank_min_keep',
        'lexical_enabled','lexical_candidates','rerank_include_aliases','query_policy_enabled',
        'knowledge_school']}
    config['school_aliases'] = list(cfg.school_aliases)
    meta = {'knowledge_sha256': hashlib.sha256(cfg.knowledge_path.read_bytes()).hexdigest(),
            'config': config, 'knowledge_count': len(docs),
            'groups': dict(Counter(c['group'] for c in cases)),
            'cases_sha256': hashlib.sha256(json.dumps(cases,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest(),
            'code_sha256': hashlib.sha256(b''.join(p.read_bytes() for p in sorted((PROJECT/'service').glob('*.py')))).hexdigest(),
            'heldout_index_rows': len(keep), 'query_embedding_reuse': True,
            'latency_note': 'rerank calls only; indexed queries reuse stored embeddings'}
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    meta_path = OUTPUT/'metadata.json'
    if meta_path.exists():
        previous=json.loads(meta_path.read_text(encoding='utf-8'))
        assert all(previous.get(k)==meta[k] for k in ('config','knowledge_sha256','cases_sha256')), 'Cache configuration changed: use another output directory'
        if previous.get('code_sha256')!=meta['code_sha256']:
            raw=OUTPUT/'raw_results.jsonl'
            assert not raw.exists() or not raw.read_text(encoding='utf-8').strip(), 'Code changed: use another output directory'
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    fresh = [c for c in cases if 'vector_row' not in c]
    vector_path = OUTPUT/'fresh_vectors.npy'
    if vector_path.exists():
        fresh_vecs = np.load(vector_path)
        assert fresh_vecs.shape == (len(fresh),cfg.embedding_dim)
    else:
        print(f'Embedding {len(fresh)} fresh queries...', flush=True)
        fresh_vecs = get_embeddings([c['query'] for c in fresh], settings=cfg)
        np.save(vector_path, fresh_vecs)
    vectors = {c['key']: v for c,v in zip(fresh, fresh_vecs)}
    cache_path = OUTPUT/'raw_results.jsonl'
    completed = {}
    if cache_path.exists():
        completed = {r['key']: r for r in map(json.loads, cache_path.read_text(encoding='utf-8').splitlines())}

    def evaluate(case):
        vec = qvec[case['vector_row']] if 'vector_row' in case else vectors[case['key']]
        local = copy.copy(hsvc if case['group'] == 'heldout' else svc)
        local.embed_fn = lambda *a, **kw: vec.copy()
        cands = local.candidates(case['query'])
        captured = {}
        class Recorder(Reranker):
            def rerank(self, query, documents, top_n):
                for attempt in range(2):
                    try:
                        result = svc.reranker.rerank(query, documents, top_n)
                        captured['ranked'] = result
                        return result
                    except RuntimeError as exc:
                        if attempt == 0 and not any(code in str(exc) for code in ('401 Client Error','403 Client Error','HTTP 401','HTTP 403')):
                            time.sleep(1)
                        else:
                            captured['error'] = str(exc)
                            raise
        local.reranker = Recorder()
        local.candidates = lambda *a, **kw: copy.deepcopy(cands)
        started = time.perf_counter()
        try:
            hits = local.search(case['query'])
        except RuntimeError as exc:
            if not captured.get('error'):
                raise
            hits=[]
        ids = [h['id'] for h in hits]
        expected = case['expected']
        rank = next((i+1 for i,x in enumerate(ids) if x in expected), None)
        ranked = [{'id': cands[i]['entry_id'], 'score': score} for i,score in captured.get('ranked', [])]
        cand_ids = [c['entry_id'] for c in cands]
        row = {**case, 'rerank_model': cfg.rerank_model, 'category': svc.knowledge_by_id[expected[0]].get('category') if expected else 'noise',
               'decision_reason': (check_query(case['query'],cfg).reason if check_query(case['query'],cfg) else ''),
               'hits': ids, 'hit_details': hits, 'rank': rank, 'top1': rank == 1,
               'recall': rank is not None, 'candidate_recall': any(x in expected for x in cand_ids),
               'vector_top1': bool(cand_ids and cand_ids[0] in expected),
               'vector_recall': any(x in expected for x in cand_ids[:5]),
               'ungated_recall': any(x['id'] in expected for x in ranked[:5]),
               'candidates': cands, 'ranked': ranked, 'error': captured.get('error', ''),
               'rerank_ms': round((time.perf_counter()-started)*1000)}
        if not row['error']:
            assert select_hits(row, cfg.rerank_score_threshold, cfg.rerank_relative_ratio,
                               cfg.top_k,cfg.rerank_min_keep) == ids
        return row

    pending = [c for c in cases if c['key'] not in completed or completed[c['key']].get('error')]
    if os.environ.get('FAQ_EVAL_OFFLINE') == '1':
        pending = []
    started = time.perf_counter()
    with cache_path.open('a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=int(os.environ.get('FAQ_EVAL_WORKERS', '4'))) as pool:
        futures = {pool.submit(evaluate, c): c for c in pending}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            completed[row['key']] = row
            f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
            if any(code in row['error'] for code in ('401 Client Error','403 Client Error','HTTP 401','HTTP 403')):
                for outstanding in futures:
                    outstanding.cancel()
                print('Authentication/quota failure: stopped remaining requests; results are incomplete.', flush=True)
                break
            if i%25 == 0 or i == len(pending):
                print(f'Completed {i}/{len(pending)}, elapsed {time.perf_counter()-started:.0f}s, errors {sum(bool(r["error"]) for r in completed.values())}', flush=True)
    rows = [completed[c['key']] for c in cases if c['key'] in completed]
    summary = {g: summarize([r for r in rows if r['group']==g]) for g in meta['groups']}
    summary['covered_all'] = summarize([r for r in rows if r['group'] in ('direct','alias')])
    by_category = {g: {cat: summarize([r for r in rows if r['group']==g and r['category']==cat])
                       for cat in sorted({r['category'] for r in rows if r['group']==g})}
                   for g in ('heldout','novel')}
    sweep = []
    for threshold in (0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6):
        for ratio in (0,0.4,0.6,0.8):
            record = {'threshold':threshold,'ratio':ratio,'groups':{}}
            for group in ('heldout','novel','noise'):
                subset = [r for r in rows if r['group']==group and not r['error']]
                output = [select_hits(r,threshold,ratio) for r in subset]
                record['groups'][group] = {'n':len(subset),
                    'top1': sum(bool(h and h[0] in r['expected']) for r,h in zip(subset,output)),
                    'recall': sum(any(x in r['expected'] for x in h) for r,h in zip(subset,output)),
                    'rejected':sum(not h for h in output),
                    'mean_returned':sum(map(len,output))/len(subset) if subset else None}
            sweep.append(record)
    result = {'metadata':meta,'summary':summary,'by_category':by_category,'parameter_sweep':sweep,
              'complete':len(rows)==len(cases) and not any(r['error'] for r in rows),
              'completed':len(rows),'expected':len(cases),
              'missing_keys':[c['key'] for c in cases if c['key'] not in completed],
              'failures':[r for r in rows if (r['expected'] and not r['top1']) or (not r['expected'] and r['hits']) or r['error']]}
    (OUTPUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('Saved', OUTPUT/'results.json',flush=True)
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    sys.exit(main())
