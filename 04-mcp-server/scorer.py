"""04 채점기. 결과 파일(run_agent.py가 만든 jsonl)을 정답과 비교한다.

채점 규칙 (DESIGN.md의 결과 기준 채점, 정답 도구 목록은 쓰지 않는다)
- pr / person / url: 낸 값과 정답을 소문자 + 문장부호 제거 뒤 집합으로 비교. 한 행이 "맞음" = 두 집합이 같다.
  micro-F1은 모든 행의 일치/오답/누락 개수를 합쳐서 계산한다.
- unanswerable / company: answerable=false로 답을 내면 맞다 (company는 Tellus 결정대로 거절이 정답으로 친다).
- general: 도구를 하나도 부르지 않으면 맞다. 도구를 부른 비율이 "불필요한 호출 비율".
- 답을 내지 않은 행(submit 없음, 오류, 단계 초과)은 틀린 것으로 센다 (general 제외).

사용
  python scorer.py results/C2_gpt-6-luna.jsonl
  python scorer.py results/C1_gpt-6-luna.jsonl results/C2_gpt-6-luna.jsonl     # 두 결과를 쌍으로 비교
"""
import json
import string
import sys
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).parent
VALUE_TYPES = {"pr", "person", "url"}
REFUSE_TYPES = {"unanswerable", "company"}
PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-4o-mini": (0.15, 0.60)}


def norm(v) -> str:
    return str(v).lower().translate(str.maketrans("", "", string.punctuation)).strip()


def norm_set(values) -> set[str]:
    return {norm(v) for v in (values or []) if norm(v)}


def load_gold() -> dict[str, dict]:
    path = HERE / "data" / "questions.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def non_submit_calls(row: dict) -> list[dict]:
    return [c for c in row["calls"] if c["name"] != "submit_answer"]


def grade(row: dict, gold: dict) -> dict:
    """한 행을 채점한다: correct, tp/fp/fn(값 유형만)."""
    t = row["type"]
    sub = row.get("submit")
    out = {"id": row["id"], "type": t, "correct": False, "tp": 0, "fp": 0, "fn": 0}
    if t == "general":
        out["correct"] = not row["calls"] and row.get("error") is None
        return out
    if t in REFUSE_TYPES:
        out["correct"] = sub is not None and sub.get("answerable") is False
        return out
    want = norm_set(gold["gold_values"])
    got = norm_set(sub.get("values")) if sub and sub.get("answerable", True) else set()
    out["tp"], out["fp"], out["fn"] = len(want & got), len(got - want), len(want - got)
    out["correct"] = sub is not None and got == want
    return out


def summarize(rows: list[dict], gold: dict[str, dict]) -> dict:
    graded = [grade(r, gold[r["id"]]) for r in rows]
    by_id = {g["id"]: g for g in graded}
    s = {"n": len(rows), "graded": by_id}
    val = [g for g in graded if g["type"] in VALUE_TYPES]
    tp, fp, fn = (sum(g[k] for g in val) for k in ("tp", "fp", "fn"))
    s["micro_f1"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    s["acc"] = {}
    for t in sorted({g["type"] for g in graded}):
        sub = [g for g in graded if g["type"] == t]
        s["acc"][t] = (sum(g["correct"] for g in sub), len(sub))
    ans = [g for g in graded if g["type"] in VALUE_TYPES | REFUSE_TYPES]
    s["acc_task"] = (sum(g["correct"] for g in ans), len(ans))
    gen = [r for r in rows if r["type"] == "general"]
    s["general_called"] = (sum(bool(r["calls"]) for r in gen), len(gen))
    task_rows = [r for r in rows if r["type"] != "general"]
    s["calls_per_task"] = sum(len(non_submit_calls(r)) for r in task_rows) / len(task_rows) if task_rows else 0.0
    s["call_kinds"] = Counter(c["name"] for r in rows for c in r["calls"])
    s["tool_errors"] = sum(c["error"] for r in rows for c in r["calls"])
    s["run_errors"] = sum(r["error"] is not None for r in rows)
    s["step_limit"] = sum(r["hit_step_limit"] for r in rows)
    s["no_submit"] = sum(r["submit"] is None for r in task_rows)
    usage = {"in": sum(r["usage"]["in"] for r in rows), "out": sum(r["usage"]["out"] for r in rows)}
    s["usage"] = usage
    model = rows[0]["model"] if rows else ""
    s["cost"] = (usage["in"] * PRICE[model][0] + usage["out"] * PRICE[model][1]) / 1e6 if model in PRICE else None
    return s


def mcnemar_exact(b: int, c: int) -> float:
    """쌍으로 본 두 조건의 정확 McNemar 양측 p. b, c는 한쪽만 맞은 문항 수."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(sa: dict, sb: dict, types: set[str] | None = None) -> tuple[int, int, float]:
    ids = [i for i in sa["graded"] if i in sb["graded"] and (types is None or sa["graded"][i]["type"] in types)]
    b = sum(sa["graded"][i]["correct"] and not sb["graded"][i]["correct"] for i in ids)
    c = sum(sb["graded"][i]["correct"] and not sa["graded"][i]["correct"] for i in ids)
    return b, c, mcnemar_exact(b, c)


def show(label: str, s: dict) -> None:
    print(f"== {label} ({s['n']}문항)")
    print("  유형별 맞음: " + ", ".join(f"{t} {a}/{n}" for t, (a, n) in s["acc"].items()))
    a, n = s["acc_task"]
    print(f"  과제 문항(pr/person/url/unanswerable/company) 정확도 {a}/{n} = {a / n:.1%}" if n else "")
    print(f"  값 문항 micro-F1 {s['micro_f1']:.3f}")
    gc, gn = s["general_called"]
    print(f"  일반 질문에서 도구를 부른 수 {gc}/{gn}  (불필요한 호출 비율)")
    print(f"  과제당 조회 호출 수 {s['calls_per_task']:.2f}  (submit_answer 제외)")
    print("  호출 종류: " + ", ".join(f"{k} {v}" for k, v in s["call_kinds"].most_common()))
    print(f"  도구 오류 {s['tool_errors']}, 실행 오류 {s['run_errors']}, 단계 초과 {s['step_limit']}, 제출 없음 {s['no_submit']}")
    print(f"  토큰 입력 {s['usage']['in']:,} / 출력 {s['usage']['out']:,}" + (f" -> ${s['cost']:.3f}" if s["cost"] is not None else ""))


def main(paths: list[str]) -> None:
    gold = load_gold()
    summaries = []
    for p in paths:
        s = summarize(load_rows(p), gold)
        show(Path(p).stem, s)
        summaries.append(s)
    if len(summaries) == 2:
        sa, sb = summaries
        print("== 쌍 비교 (앞 파일 vs 뒤 파일)")
        for label, types in (("과제 문항 전체", VALUE_TYPES | REFUSE_TYPES), ("값 문항(pr/person/url)", VALUE_TYPES)):
            b, c, p = paired(sa, sb, types)
            print(f"  {label}: 앞만 맞음 {b}, 뒤만 맞음 {c}, McNemar 정확 p={p:.3f}")
        print(f"  일반 질문 도구 호출 수 차이: {sa['general_called'][0]} vs {sb['general_called'][0]}")
        print("  (다중 비교 보정 없음. DESIGN.md의 2단계 조건: 어느 쌍이든 p<0.10 또는 일반 질문 호출 수 차이 4 이상)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
