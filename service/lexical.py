"""轻量 BM25：中文二/三元词片段与英文、数字词，无额外运行依赖。"""
import math
import re
from collections import Counter, defaultdict

from .query_policy import needs_context, normalized

_STOP = {"怎么", "如何", "什么", "多少", "时候", "是否", "可以", "需要", "学校", "学生", "问题", "一下", "请问", "怎么办", "是什么", "为什么"}


def tokens(text):
    out = []
    for part in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", normalized(text)):
        if part.isascii():
            out.append(part)
        else:
            for n in (2, 3):
                out.extend(part[i:i+n] for i in range(len(part)-n+1) if part[i:i+n] not in _STOP)
    return out


class LexicalIndex:
    def __init__(self, knowledge_list):
        self.postings = defaultdict(list)
        self.lengths = {}
        for doc in knowledge_list:
            aliases = [a for a in (doc.get("aliases") or []) if a and not needs_context(str(a))]
            text = "\n".join([doc["question"], *map(str, aliases), doc["answer"]])
            counts = Counter(tokens(text))
            self.lengths[doc["id"]] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((doc["id"], count))
        self.size = len(self.lengths)
        self.avg_length = sum(self.lengths.values()) / max(1, self.size)

    def search(self, query, top_k=4):
        query_terms = set(tokens(query))
        scores, matched = defaultdict(float), defaultdict(set)
        for term in query_terms:
            rows = self.postings.get(term, [])
            idf = math.log(1 + (self.size-len(rows)+0.5)/(len(rows)+0.5))
            for doc_id, count in rows:
                length = self.lengths[doc_id] / max(1, self.avg_length)
                scores[doc_id] += idf*count*2.2/(count+1.2*(0.4+0.6*length))
                matched[doc_id].add(term)
        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
        return [
            {"entry_id": doc_id, "lexical_score": scores[doc_id], "matched_terms": sorted(matched[doc_id])}
            for doc_id in ranked
            if len(matched[doc_id]) >= min(2, len(query_terms))
            and len(matched[doc_id])/max(1, len(query_terms)) >= 0.2
        ][:max(0, top_k)]
