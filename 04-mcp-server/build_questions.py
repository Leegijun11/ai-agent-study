"""고정 질문 92개를 만든다: development.jsonl의 pr 13 + person 19 + url 2 + unanswerable 38 + company 12
(content 유형은 뺀다) + general_questions.json의 일반 질문 8개. 결과는 data/questions.jsonl (저장소에 올리지 않는다).
실행: python build_questions.py"""
import json
from collections import Counter
from pathlib import Path

from corpus import HERB_DIR

HERE = Path(__file__).parent
OUT = HERE / "data" / "questions.jsonl"
KEEP_TYPES = {"pr", "person", "url", "unanswerable", "company"}


def main():
    rows = []
    for line in (HERB_DIR / "development.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] not in KEEP_TYPES:
            continue
        rows.append({"id": r["id"], "product": r["product"], "question": r["question"], "type": r["type"],
                     "gold_values": r["ground_truth"], "gold_evidence": r["citations"]})
    for g in json.loads((HERE / "general_questions.json").read_text(encoding="utf-8")):
        rows.append({**g, "type": "general", "gold_values": [], "gold_evidence": []})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(len(rows), dict(Counter(r["type"] for r in rows)))


if __name__ == "__main__":
    main()
