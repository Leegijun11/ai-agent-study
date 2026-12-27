"""우리 채점기(grader.py)와 공식 채점 함수(bfcl-eval의 ast_checker)의 판정을 같은 응답으로 대조한다.

사용 (bfcl-eval이 설치된 환경의 python으로 실행, API 호출 없음):
  python crosscheck_official.py results/dev_baseline.jsonl [results/final_a_baseline.jsonl ...]

- 저장된 결과 파일의 LLM 호출 응답을 공식 ast_checker에 넣고, 우리 판정(correct)과 문제별로 비교한다.
- 공식 채점 함수는 정답 데이터(possible_answer)와 도구 정의(function)를 입력으로 받는다. 입력은 우리가 내려받은 v3 데이터를 쓴다.
- irrelevance 계열은 공식 채점이 "도구 호출이 없으면 맞음"이라서 그 규칙을 그대로 쓴다.
- 도구 이름은 OpenAI용 설정(점을 밑줄로 바꿈)에 맞춰 밑줄 이름으로 넘긴다.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from bfcl_eval.constants.enums import Language  # noqa: E402
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: E402

import run_eval  # noqa: E402
from grader import to_api_name  # noqa: E402

OFFICIAL_MODEL = "gpt-4o-mini-2024-07-18-FC"  # 점을 밑줄로 바꾸는 OpenAI 함수 호출용 설정


def official_verdict(item: dict, calls: list[dict]) -> tuple[bool, str]:
    """(맞음 여부, 공식 오류 종류). 정답이 비어 있으면 호출 없음이 정답."""
    if not item["gold"]:
        return len(calls) == 0, "" if not calls else "irrelevance_error:decoder_success"
    model_output = [{to_api_name(c["name"]): c["arguments"]} for c in calls]
    try:
        r = ast_checker(item["function"], model_output, item["gold"], Language.PYTHON, item["category"], OFFICIAL_MODEL)
    except Exception as e:  # 공식 함수가 예외를 내는 입력
        return False, f"exception:{type(e).__name__}"
    return bool(r["valid"]), "" if r["valid"] else r.get("error_type", "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = [Path(p) for p in sys.argv[1:]]
    cache = {}
    for path in paths:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r["repeat"] == 0 and r["error"] is None]
        stats = defaultdict(Counter)
        diff = []
        for r in rows:
            cat = r["category"]
            if cat not in cache:
                cache[cat] = {i["id"]: i for i in run_eval.load_category(HERE / "data", cat)}
            item = cache[cat][r["id"]]
            off, why = official_verdict(item, r["calls"])
            ours = r["correct"]
            key = "같음(둘 다 맞음)" if ours and off else "같음(둘 다 틀림)" if not ours and not off else "우리만 맞음" if ours else "공식만 맞음"
            stats[cat][key] += 1
            if ours != off:
                diff.append((r["id"], ours, off, why, r["calls"], item["gold"]))
        print(f"\n===== {path.name} (문제 {len(rows)}개) =====")
        print(f"{'범주':24s} {'둘다맞음':>8s} {'둘다틀림':>8s} {'우리만맞음':>9s} {'공식만맞음':>9s} {'우리 정답률':>9s} {'공식 정답률':>9s}")
        tot = Counter()
        for cat in sorted(stats):
            s = stats[cat]
            n = sum(s.values())
            ours_ok = s["같음(둘 다 맞음)"] + s["우리만 맞음"]
            off_ok = s["같음(둘 다 맞음)"] + s["공식만 맞음"]
            print(f"{cat:24s} {s['같음(둘 다 맞음)']:8d} {s['같음(둘 다 틀림)']:8d} {s['우리만 맞음']:9d} {s['공식만 맞음']:9d} {ours_ok / n * 100:8.1f}% {off_ok / n * 100:8.1f}%")
            tot.update(s)
        n = sum(tot.values())
        agree = tot["같음(둘 다 맞음)"] + tot["같음(둘 다 틀림)"]
        print(f"판정이 같은 문제: {agree}/{n}, 다른 문제: {n - agree}개")
        for i, ours, off, why, calls, gold in diff:
            print(f"\n- {i}: 우리 {'맞음' if ours else '틀림'} / 공식 {'맞음' if off else '틀림'} ({why})")
            print("  응답:", json.dumps(calls, ensure_ascii=False)[:300])
            print("  정답:", json.dumps(gold, ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
