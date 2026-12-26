"""틀린 문제를 문제 / 정답 / LLM이 낸 호출 순서로 보여 준다.

사용: python show_wrong.py results/dev_baseline.jsonl [--category irrelevance] [--limit 5]
같은 문제는 반복해도 한 번만 보여 준다(처음 반복의 결과).
"""
import argparse
import json
import sys
from pathlib import Path

import run_eval


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--category")
    ap.add_argument("--limit", type=int, default=0, help="0이면 전부")
    ap.add_argument("--data", type=Path, default=run_eval.HERE / "data")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.results.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, wrong = set(), []
    for r in rows:
        if r["id"] in seen or r["correct"] or r["error"]:
            continue
        if args.category and r["category"] != args.category:
            continue
        seen.add(r["id"])
        wrong.append(r)
    if args.limit:
        wrong = wrong[: args.limit]

    cache = {}
    for r in wrong:
        if r["category"] not in cache:
            cache[r["category"]] = {i["id"]: i for i in run_eval.load_category(args.data, r["category"])}
        item = cache[r["category"]][r["id"]]
        print("=" * 70)
        print(f"{r['id']}  ({r['category']})")
        print("질문:", json.dumps(item["question"][0], ensure_ascii=False))
        print("제공된 도구:", ", ".join(f["name"] for f in item["function"]))
        print("정답:", json.dumps(item["gold"], ensure_ascii=False) if item["gold"] else "(도구를 부르면 안 됨)")
        print("LLM:", json.dumps(r["calls"], ensure_ascii=False) if r["calls"] else "(도구를 안 불렀음)")
    print(f"\n틀린 문제 {len(wrong)}개 출력")


if __name__ == "__main__":
    main()
