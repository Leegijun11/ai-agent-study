"""tool_search.py의 검색과 지표를 LLM 없이 확인한다.

python 03-tool-selection-eval/test_tool_search.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tool_search as s

# 1. BM25: 질문의 단어가 이름과 설명에 있는 도구가 맨 위, 일치가 없으면 점수 0이라 이름순
docs = {"get_stock_price": "get_stock_price: Get the current stock price of a symbol",
        "create_document": "create_document: Create a Word document",
        "empty_tool": "empty_tool"}
r = s.BM25(docs).rank("what is the stock price")
assert r[0] == "get_stock_price", r
assert s.BM25(docs).rank("zzz qqq") == sorted(docs)
print("1. BM25 순위, 일치 없을 때 이름순: 통과")

# 2. 토큰: 밑줄/하이픈을 단어로 나누고, 한자는 글자 하나씩, 한글은 무시
assert s.tokenize("get-weibo_trending 微博 热搜 abc") == ["get", "weibo", "trending", "微", "博", "热", "搜", "abc"]
print("2. 토큰 나누기: 통과")

# 3. 지표: 완벽한 순위는 전부 100%, 정답이 순위 밖이면 0%, 일부만 들어오면 비율
tasks = [{"id": "a", "gold": ["x", "y"]}, {"id": "b", "gold": ["z"]}]
perfect = {"a": ["x", "y", "p", "q"], "b": ["z", "p", "q", "x"]}
m = s.metrics(perfect, tasks, ks=(2,))[2]
assert m == {"hit": 1.0, "recall": 1.0, "all": 1.0}, m
bad = {"a": ["p", "q", "x", "y"], "b": ["p", "q", "z", "x"]}
m = s.metrics(bad, tasks, ks=(2,))[2]
assert m == {"hit": 0.0, "recall": 0.0, "all": 0.0}, m
half = {"a": ["x", "p", "y", "q"], "b": ["p", "z", "q", "x"]}
m = s.metrics(half, tasks, ks=(2,))[2]
assert abs(m["recall"] - 2 / 3) < 1e-9 and m["hit"] == 1.0 and m["all"] == 0.5, m
print("3. hit/recall/정답 전부 지표: 통과")


# 4. 임베딩 순위: 가짜 클라이언트(질문과 같은 방향의 벡터가 가장 가까움)로 끝까지 돌려 본다
class FakeClient:
    class embeddings:
        @staticmethod
        def create(model, input):
            from types import SimpleNamespace as N
            vec = {"t1: a": [1, 0], "t2: b": [0, 1], "question about a": [0.9, 0.1], "question about b": [0.1, 0.9]}
            return N(data=[N(embedding=vec[x]) for x in input])


pool = {"t1": {"description": "a"}, "t2": {"description": "b"}}
tasks = [{"id": "q1", "question": "question about a", "gold": ["t1"]}, {"id": "q2", "question": "question about b", "gold": ["t2"]}]
import tempfile
with tempfile.TemporaryDirectory() as d:
    rk = s.rank_by_embedding(pool, tasks, "fake", Path(d) / "c.json", client=FakeClient())
assert rk["q1"][0] == "t1" and rk["q2"][0] == "t2", rk
print("4. 임베딩 순위(가짜 클라이언트): 통과")
print("\n전부 통과")
