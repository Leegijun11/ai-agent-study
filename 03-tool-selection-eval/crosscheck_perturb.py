"""우리 채점기와 공식 ast_checker가 "일부러 바꾼 응답"에 어떻게 다르게 판정하는지 본다.

정답에서 만든 완벽한 응답의 값을 한 가지 방식으로 바꾼다(정수를 실수로, 문자열에 괄호를 붙임 등).
실행: bfcl-eval이 설치된 python으로 `python crosscheck_perturb.py` (API 호출 없음).
"""
import json
import sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import run_eval
from grader import grade
from test_grader import perfect_calls
from crosscheck_official import official_verdict

def mutate(v, kind):
    if kind == "int->float" and isinstance(v, int) and not isinstance(v, bool): return float(v)
    if kind == "float->int" and isinstance(v, float) and v == int(v): return int(v)
    if kind == "number->str" and isinstance(v, (int, float)) and not isinstance(v, bool): return str(v)
    if kind == "str->paren" and isinstance(v, str): return "(" + v + ")"
    if kind == "str->quote" and isinstance(v, str): return "'" + v + "'"
    if kind == "bool->int" and isinstance(v, bool): return int(v)
    if kind == "int->bool" and v in (0, 1) and not isinstance(v, bool): return bool(v)
    if kind == "str->upper_space" and isinstance(v, str): return " " + v.upper() + " "
    return v
def apply(args, kind):
    out = {}
    for k, v in args.items():
        if isinstance(v, dict): out[k] = apply(v, kind)
        elif isinstance(v, list): out[k] = [mutate(x, kind) for x in v]
        else: out[k] = mutate(v, kind)
    return out
kinds = ["int->float","float->int","number->str","str->paren","str->quote","bool->int","int->bool","str->upper_space"]
cats = ["simple","multiple","parallel","parallel_multiple","live_simple","live_multiple","live_parallel","live_parallel_multiple"]
res = {k: Counter() for k in kinds}
ex = {}
for cat in cats:
    for it in run_eval.load_category(HERE / "data", cat):
        base = perfect_calls(it["gold"])
        for kind in kinds:
            calls = [{"name": c["name"], "arguments": apply(c["arguments"], kind)} for c in base]
            if json.dumps(calls, sort_keys=True) == json.dumps(base, sort_keys=True): continue
            ours = grade(calls, it["gold"]); off, why = official_verdict(it, calls)
            res[kind][(ours, off)] += 1
            if ours != off: ex.setdefault(kind, (it["id"], json.dumps(calls, ensure_ascii=False)[:200], why))
print(f"{'변형':18s} {'변형된 문제':>8s} {'둘 다 맞음':>9s} {'둘 다 틀림':>9s} {'우리만 맞음':>10s} {'공식만 맞음':>10s}")
for kind in kinds:
    c = res[kind]; n = sum(c.values())
    print(f"{kind:18s} {n:8d} {c[(True,True)]:9d} {c[(False,False)]:9d} {c[(True,False)]:10d} {c[(False,True)]:10d}")
for kind, (i, calls, why) in ex.items(): print(f"\n[{kind}] 예: {i} 공식 오류: {why}\n  {calls}")
