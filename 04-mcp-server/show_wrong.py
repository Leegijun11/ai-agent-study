"""틀린 문항을 읽기 쉬운 텍스트 파일로 만든다 (H2: 실패 원인 읽기용).
사용: python show_wrong.py C2            -> results/wrong_C2.txt
      python show_wrong.py C2 --replay   -> 각 도구 호출의 결과 앞부분도 같이 적는다 (같은 서버로 다시 실행, 무료)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import scorer

HERE = Path(__file__).parent
CAT = {
    "limit": "한도에서 끊김 (8단계 안에 제출 못 함)",
    "should_refuse": "거절해야 하는데 답을 냄",
    "wrong_refuse": "답이 있는데 거절함",
    "wrong_value": "값이 틀림",
    "no_submit": "제출 없이 끝남",
}


def category(row: dict, g: dict) -> str:
    sub = row["submit"]
    if sub is None:
        return "limit" if row["hit_step_limit"] else "no_submit"
    refused = sub.get("answerable") is False
    if row["type"] in scorer.REFUSE_TYPES:
        return "should_refuse"
    return "wrong_refuse" if refused else "wrong_value"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("condition")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--snippet", type=int, default=250)
    ap.add_argument("--per-category", type=int, help="분류마다 무작위로 N개만 (시드 고정)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    gold = scorer.load_gold()
    rows = scorer.load_rows(str(HERE / "results" / f"{a.condition}_{a.model}.jsonl"))
    tools_cache = {}
    if a.replay:
        from corpus import Corpus
        from tools import make_tools

        def tool_fn(product):
            if product not in tools_cache:
                ts = "A" if a.condition == "C1" else "B"
                tools_cache[product] = {n: f for n, f, _ in make_tools(Corpus(product), ts, "avoid" if a.condition == "C3" else "basic", 3000)[0]}
            return tools_cache[product]

    wrong = [(r, gold[r["id"]]) for r in rows if r["type"] != "general" and not scorer.grade(r, gold[r["id"]])["correct"]]
    cats = Counter(category(r, g) for r, g in wrong)
    total_wrong = len(wrong)
    if a.per_category:
        import random
        rng = random.Random(a.seed)
        picked = []
        for k in CAT:
            group = [x for x in wrong if category(*x) == k]
            picked += rng.sample(group, min(a.per_category, len(group)))
        wrong = picked
    lines = [f"조건 {a.condition} ({a.model}): 틀린 과제 문항 {total_wrong}개" + (f" 중 분류별 무작위 {a.per_category}개(시드 {a.seed}) = {len(wrong)}개" if a.per_category else ""), ""]
    lines += [f"  {CAT[k]}: {v}개" for k, v in cats.most_common()]
    lines += ["", "=" * 70]
    for n, (r, g) in enumerate(wrong, 1):
        c = category(r, g)
        lines += ["", f"[{n}] 유형: {r['type']} | 제품: {r['product']} | 원인 분류: {CAT[c]}", f"질문: {g['question']}"]
        lines.append(f"정답: {'거절(answerable=false)이 정답' if r['type'] in scorer.REFUSE_TYPES else g['gold_values']}")
        sub = r["submit"]
        lines.append(f"모델의 제출: {json.dumps(sub, ensure_ascii=False)[:500] if sub else '(제출 없음)'}")
        lines.append(f"조회 {len([x for x in r['calls'] if x['name'] != 'submit_answer'])}번, 단계 {r['steps']}")
        for i, call in enumerate(r["calls"], 1):
            lines.append(f"  {i}. {call['name']} {json.dumps(call['args'], ensure_ascii=False)[:160]}  -> 결과 {call['result_chars']}자")
            if a.replay and call["name"] != "submit_answer" and isinstance(call["args"], dict):
                try:
                    out = tool_fn(r["product"])[call["name"]](**call["args"])
                    lines.append("     " + " ".join(out.split())[: a.snippet])
                except Exception as e:  # noqa
                    lines.append(f"     (재실행 실패: {e})")
        lines.append("-" * 70)
    out = HERE / "results" / f"wrong_{a.condition}{'_sample' if a.per_category else ''}.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"{out}  ({len(wrong)}개)")
    for k, v in cats.most_common():
        print(f"  {CAT[k]}: {v}")


if __name__ == "__main__":
    main()
