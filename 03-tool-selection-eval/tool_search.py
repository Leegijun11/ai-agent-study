"""03 도구 선택 평가: 도구 검색 (LiveMCPBench 508개 도구에서 질문과 가까운 상위 k개 찾기).

검색 대상 글: "<도구 이름>: <도구 설명>" (입력값 정의는 쓰지 않는다). 검색어: 질문 그대로.
방법 두 가지: bm25(키워드 일치, 직접 구현), emb(OpenAI 임베딩의 코사인 유사도).

사용 예 (03-tool-selection-eval 폴더에서)
  python tool_search.py --method bm25                 # 검색 지표(hit@k, recall@k)를 출력하고 results/search_bm25.json 저장
  python tool_search.py --method emb                  # 임베딩 호출 필요(.env의 키). 계산한 벡터는 data/ 에 캐시
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from run_eval_e import load_pool, load_tasks

HERE = Path(__file__).parent
TOKEN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")  # 영문/숫자 단어, 한자는 글자 하나씩
KS = (5, 10, 20, 50)
QUERY_MAX_CHARS = 2000


def doc_text(name: str, tool: dict) -> str:
    desc = (tool.get("description") or "").strip()
    return f"{name}: {desc}" if desc else name


def query_text(task: dict) -> str:
    """검색어는 질문 그대로이되 앞 2000자까지만 쓴다. 문제 하나(3a5cfe49)가 base64 이미지 18,686자를 담고 있어
    임베딩 API의 입력 한도(8192 토큰)를 넘기 때문이다. BM25에도 똑같이 적용한다."""
    return task["question"][:QUERY_MAX_CHARS]


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower().replace("_", " ").replace("-", " "))


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {n: _count(tokenize(t)) for n, t in docs.items()}
        self.len = {n: sum(c.values()) for n, c in self.tf.items()}
        self.avg = sum(self.len.values()) / len(self.len)
        df = {}
        for c in self.tf.values():
            for w in c:
                df[w] = df.get(w, 0) + 1
        n_docs = len(docs)
        self.idf = {w: math.log((n_docs - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}

    def rank(self, query: str) -> list[str]:
        q = set(tokenize(query))
        scores = {}
        for n, c in self.tf.items():
            s = 0.0
            for w in q:
                if w in c:
                    f = c[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[n] / self.avg))
            scores[n] = s
        return sorted(scores, key=lambda n: (-scores[n], n))


def _count(tokens: list[str]) -> dict[str, int]:
    out = {}
    for t in tokens:
        out[t] = out.get(t, 0) + 1
    return out


def embed_texts(client, model: str, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 100):
        resp = client.embeddings.create(model=model, input=texts[i:i + 100])
        out += [d.embedding for d in resp.data]
    return out


def rank_by_embedding(pool: dict[str, dict], tasks: list[dict], model: str, cache: Path, client=None) -> dict[str, list[str]]:
    names = sorted(pool)
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    need_tools = [n for n in names if "tool:" + n not in cached]
    need_tasks = [t for t in tasks if "task:" + t["id"] not in cached]
    if need_tools or need_tasks:
        if client is None:
            from dotenv import load_dotenv
            from openai import OpenAI
            load_dotenv(HERE.parent / ".env")
            client = OpenAI()
        texts = [doc_text(n, pool[n]) for n in need_tools] + [query_text(t) for t in need_tasks]
        vecs = embed_texts(client, model, texts)
        for key, v in zip(["tool:" + n for n in need_tools] + ["task:" + t["id"] for t in need_tasks], vecs):
            cached[key] = v
        cache.write_text(json.dumps(cached), encoding="utf-8")
    try:
        import numpy as np
        M = np.array([cached["tool:" + n] for n in names])
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
        rankings = {}
        for t in tasks:
            q = np.array(cached["task:" + t["id"]])
            sims = M @ (q / np.linalg.norm(q))
            order = sorted(range(len(names)), key=lambda i: (-sims[i], names[i]))
            rankings[t["id"]] = [names[i] for i in order]
        return rankings
    except ImportError:
        def unit(v):
            n = math.sqrt(sum(x * x for x in v))
            return [x / n for x in v]
        tool_vecs = {n: unit(cached["tool:" + n]) for n in names}
        rankings = {}
        for t in tasks:
            q = unit(cached["task:" + t["id"]])
            sims = {n: sum(a * b for a, b in zip(v, q)) for n, v in tool_vecs.items()}
            rankings[t["id"]] = sorted(names, key=lambda n: (-sims[n], n))
        return rankings


def metrics(rankings: dict[str, list[str]], tasks: list[dict], ks=KS) -> dict[int, dict]:
    out = {}
    total_gold = sum(len(t["gold"]) for t in tasks)
    for k in ks:
        hit = found = full = 0
        for t in tasks:
            top = set(rankings[t["id"]][:k])
            got = sum(g in top for g in t["gold"])
            hit += got > 0
            found += got
            full += got == len(t["gold"])
        out[k] = {"hit": hit / len(tasks), "recall": found / total_gold, "all": full / len(tasks)}
    return out


def print_metrics(m: dict[int, dict], n_pool: int) -> None:
    print(f"\n{'k':>4s} {'hit@k':>7s} {'recall@k':>9s} {'정답 전부':>9s} {'무작위 기대 recall':>18s}")
    for k, v in m.items():
        print(f"{k:4d} {v['hit'] * 100:6.1f}% {v['recall'] * 100:8.1f}% {v['all'] * 100:8.1f}% {k / n_pool * 100:17.1f}%")


def get_rankings(method: str, pool, tasks, args, client=None) -> dict[str, list[str]]:
    if method == "bm25":
        index = BM25({n: doc_text(n, t) for n, t in pool.items()})
        return {t["id"]: index.rank(query_text(t)) for t in tasks}
    return rank_by_embedding(pool, tasks, args.embed_model, args.data / "livemcpbench" / f"emb_{args.embed_model}.json", client)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--method", choices=["bm25", "emb"], required=True)
    ap.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "text-embedding-3-small"))
    args = ap.parse_args()

    pool = load_pool(args.data)
    tasks = load_tasks(args.data, pool)
    rankings = get_rankings(args.method, pool, tasks, args)
    print(f"방법 {args.method}: 도구 {len(pool)}개, 문제 {len(tasks)}개")
    print_metrics(metrics(rankings, tasks), len(pool))
    out = HERE / "results" / f"search_{args.method}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({k: v[:100] for k, v in rankings.items()}), encoding="utf-8")
    print(f"\n저장: {out} (문제마다 상위 100개)")


if __name__ == "__main__":
    main()
