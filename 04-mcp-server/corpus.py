"""Tellus 말뭉치(제품 하나)를 읽어 읽기 전용 조회 기능을 제공한다.

- 데이터는 저장소에 없다. 환경변수 HERB_DIR(기본: ../Tellus/data/herb)에서 읽는다.
- Tellus 과제 규칙상 쓰면 안 되는 team, customers 필드는 읽자마자 버리고 어디에도 노출하지 않는다.
- 제품은 LLM 인자가 아니라 서버를 띄울 때 정한다(환경변수 PRODUCT). 02에서 배운
  "범위는 호출자가 아니라 서버가 정한다"의 적용이다.
- 이 모듈은 print를 쓰지 않는다. stdio MCP 서버에서 표준출력은 통신 채널이다.
"""
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_HERB = HERE.parents[1] / "Tellus" / "data" / "herb"
HERB_DIR = Path(os.environ.get("HERB_DIR", str(DEFAULT_HERB)))
PRODUCTS = ["AnomalyForce", "AutoTuneForce", "EdgeForce", "ForecastForce", "SearchFlow", "SearchForce"]
TOKEN = re.compile(r"[a-z0-9]+")
KEEP = ("slack", "prs", "documents", "meeting_transcripts", "urls")  # 이 다섯 가지만 쓴다


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """작은 BM25(k1=1.5, b=0.75). 문서 수가 수천 개라 외부 패키지 없이 직접 쓴다."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = documents
        self.tf = [defaultdict(int) for _ in documents]
        df: dict[str, int] = defaultdict(int)
        for i, doc in enumerate(documents):
            for token in doc:
                self.tf[i][token] += 1
            for token in self.tf[i]:
                df[token] += 1
        n = len(documents)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.avg = (sum(len(d) for d in documents) / n) if n else 0.0

    def score(self, query: list[str], index: int) -> float:
        total, length = 0.0, len(self.docs[index])
        for token in set(query):
            f = self.tf[index].get(token)
            if f:
                denom = f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                total += self.idf[token] * f * (self.k1 + 1) / denom
        return total

    def rank(self, query: list[str], candidates: list[int] | None = None) -> list[tuple[float, int]]:
        pool = range(len(self.docs)) if candidates is None else candidates
        scored = [(self.score(query, i), i) for i in pool]
        return sorted([s for s in scored if s[0] > 0], key=lambda s: (-s[0], s[1]))


def _date(message_id: str) -> str:
    """슬랙 id 앞부분(20260218)을 2026-02-18로."""
    head = message_id.split("-")[0]
    return f"{head[:4]}-{head[4:6]}-{head[6:8]}" if len(head) == 8 else head


class Corpus:
    def __init__(self, product: str, herb_dir: Path | None = None):
        if product not in PRODUCTS:
            raise ValueError(f"알 수 없는 제품: {product}")
        path = (herb_dir or HERB_DIR) / "targets" / f"{product}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw = {k: raw.get(k, []) for k in KEEP}  # team, customers는 여기서 버린다
        self.product = product

        self.messages = []
        for item in raw["slack"]:
            user = item["Message"]["User"]
            self.messages.append({
                "id": item["id"], "channel": item["Channel"]["name"], "date": _date(item["id"]),
                "time": str(user.get("timestamp", "")), "author": str(user.get("userId", "")),
                "text": str(user.get("text", "")),
            })
        self.by_day: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m in self.messages:
            self.by_day[(m["channel"], m["date"])].append(m)

        self.prs = raw["prs"]
        self.records = {}  # 문서, 회의록, URL을 한 사전에 (id -> 정리한 사본)
        for d in raw["documents"]:
            self.records[d["id"]] = {"id": d["id"], "kind": "documents", "type": d.get("type", ""),
                                     "date": str(d.get("date", "")), "author": str(d.get("author", "")),
                                     "text": str(d.get("content", ""))}
        for m in raw["meeting_transcripts"]:
            self.records[m["id"]] = {"id": m["id"], "kind": "meetings", "type": m.get("document_type", ""),
                                     "date": str(m.get("date", "")),
                                     "participants": [str(p) for p in m.get("participants", [])],
                                     "text": str(m.get("transcript", ""))}
        for u in raw["urls"]:
            self.records[u["id"]] = {"id": u["id"], "kind": "urls", "link": str(u.get("link", "")),
                                     "text": str(u.get("description", ""))}

        self._slack_bm25 = BM25([tokenize(f"{m['channel']} {m['author']} {m['text']}") for m in self.messages])
        self._pr_bm25 = BM25([tokenize(f"{p.get('title', '')} {p.get('summary', '')}") for p in self.prs])
        self._rec_ids = list(self.records)
        self._rec_bm25 = BM25([tokenize(self.records[i]["text"][:4000] + " " + self.records[i].get("type", ""))
                               for i in self._rec_ids])

    # ---- Slack ----
    def search_slack(self, query: str, channel: str | None = None, date: str | None = None, limit: int = 10):
        pool = [i for i, m in enumerate(self.messages)
                if (not channel or m["channel"] == channel) and (not date or m["date"] == date)]
        ranked = self._slack_bm25.rank(tokenize(query), pool)
        return [self.messages[i] for _, i in ranked[:limit]], len(ranked)

    def slack_day(self, channel: str, date: str) -> list[dict]:
        return self.by_day.get((channel, date), [])

    # ---- PR ----
    @staticmethod
    def pr_status(pr: dict) -> str:
        if pr.get("state") == "open":
            return "open"
        return "merged" if str(pr.get("merged")) == "True" else "closed_unmerged"

    def list_prs(self, status: str | None = None, author: str | None = None, text: str | None = None):
        idx = [i for i, p in enumerate(self.prs)
               if (not status or self.pr_status(p) == status)
               and (not author or author.lower() in str(p.get("user", {}).get("login", "")).lower())]
        if text:
            idx = [i for _, i in self._pr_bm25.rank(tokenize(text), idx)]
        return [self.prs[i] for i in idx]

    def get_pr(self, ref: str):
        ref = ref.strip()
        for p in self.prs:
            if ref in (p.get("link"), str(p.get("number")), p.get("id")) or p.get("link", "").endswith("/pull/" + ref):
                return p
        return None

    # ---- 집계 (count_by 도구용) ----
    def count_slack(self, query: str | None, group_by: str):
        words = set(tokenize(query or ""))
        key = {"author": "author", "channel": "channel", "date": "date"}[group_by]
        counts: dict[str, int] = defaultdict(int)
        total = 0
        for m in self.messages:
            if words and not words <= set(tokenize(m["text"])):
                continue
            counts[m[key]] += 1
            total += 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), total

    def count_prs(self, query: str | None, status: str | None, group_by: str):
        words = set(tokenize(query or ""))
        counts: dict[str, int] = defaultdict(int)
        total = 0
        for p in self.prs:
            if status and self.pr_status(p) != status:
                continue
            if words and not words <= set(tokenize(f"{p.get('title', '')} {p.get('summary', '')}")):
                continue
            key = self.pr_status(p) if group_by == "status" else str(p.get("user", {}).get("login", ""))
            counts[key] += 1
            total += 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), total

    # ---- 문서, 회의록, URL ----
    def list_records(self, kind: str):
        return [r for r in self.records.values() if r["kind"] == kind]

    def get_record(self, record_id: str):
        return self.records.get(record_id.strip())

    def search_records(self, query: str, limit: int = 5):
        ranked = self._rec_bm25.rank(tokenize(query))
        return [self.records[self._rec_ids[i]] for _, i in ranked[:limit]]

    def search_prs(self, query: str, limit: int = 5):
        return [self.prs[i] for _, i in self._pr_bm25.rank(tokenize(query))[:limit]]
