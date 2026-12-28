"""run_eval_e.py의 후보 구성과 채점 규칙을 LLM 없이 확인한다.

python 03-tool-selection-eval/test_run_eval_e.py   (data/ 에 LiveMCPBench 파일이 있어야 함)
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import run_eval_e as e

root = Path(__file__).parent / "data"
pool = e.load_pool(root)
tasks = e.load_tasks(root, pool)

# 1. 문제 수와 풀 크기가 README와 같다
assert len(pool) == 508, len(pool)
assert len(tasks) == 90, len(tasks)
print("1. 풀 508개, 채점 가능 문제 90개: 통과")

# 2. 후보 목록: 크기가 맞고, 정답이 전부 들어 있고, 중복이 없다
for size in (20, 50):
    for t in tasks:
        names = e.build_candidates(t, pool, size, 0)
        assert len(names) == size and len(set(names)) == size, (t["id"], size)
        assert set(t["gold"]) <= set(names), (t["id"], size)
        assert all(n in pool for n in names)
print("2. 후보 20/50개: 크기, 중복 없음, 정답 전부 포함 통과")

# 3. 50개 목록이 20개 목록을 포함하고, 같은 seed면 같고 seed가 다르면 다르다
for t in tasks:
    assert set(e.build_candidates(t, pool, 20, 0)) <= set(e.build_candidates(t, pool, 50, 0)), t["id"]
assert e.build_candidates(tasks[0], pool, 20, 0) == e.build_candidates(tasks[0], pool, 20, 0)
assert e.build_candidates(tasks[0], pool, 20, 0) != e.build_candidates(tasks[0], pool, 20, 1)
print("3. 50개가 20개를 포함, seed 고정/변경: 통과")

# 4. 정답이 늘 맨 앞에 오지 않는다
first_is_gold = sum(e.build_candidates(t, pool, 20, 0)[0] in t["gold"] for t in tasks)
assert first_is_gold < len(tasks) * 0.5, first_is_gold
print(f"4. 정답이 맨 앞인 문제 {first_is_gold}/{len(tasks)}: 통과")

# 5. 채점 규칙
g = ["a", "b"]
assert e.judge(["a"], g) == (True, True)
assert e.judge(["a", "b"], g) == (True, True)
assert e.judge([], g) == (False, False)
assert e.judge(["x"], g) == (False, False)
assert e.judge(["a", "x"], g) == (False, True)
print("5. 채점 규칙 (일부 정답+엉뚱한 도구는 틀림, 호출 없음은 틀림): 통과")


# 6. 가짜 LLM으로 끝까지 돌려 본다 (정답 도구 하나를 부르는 모델)
class FakeClient:
    def __init__(self, tasks):
        self.by_q = {t["question"]: t for t in tasks}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, tools, temperature):
        t = self.by_q[messages[0]["content"]]
        offered = {x["function"]["name"] for x in tools}
        assert set(t["gold"]) <= offered
        call = SimpleNamespace(function=SimpleNamespace(name=t["gold"][0]))
        msg = SimpleNamespace(tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1))


called, usage, err = e.ask(FakeClient(tasks), "x", tasks[0], e.to_openai_tools(e.build_candidates(tasks[0], pool, 20, 0), pool))
assert err is None and called == [tasks[0]["gold"][0]] and usage == {"in": 10, "out": 1}
print("6. 가짜 LLM 한 번 호출: 통과")
# 7. 옛 형식(draft-4) 스키마를 고치고, 모든 도구에 불리언 경계값이 남지 않는다
assert e.fix_draft4({"type": "integer", "exclusiveMinimum": True, "minimum": 0}) == {"type": "integer", "exclusiveMinimum": 0}
assert e.fix_draft4({"type": "integer", "exclusiveMinimum": False, "minimum": 0}) == {"type": "integer", "minimum": 0}
assert e.fix_draft4({"maximum": 5, "exclusiveMaximum": True}) == {"exclusiveMaximum": 5}


def has_bool_bound(n):
    if isinstance(n, dict):
        return any((k in ("exclusiveMinimum", "exclusiveMaximum") and isinstance(v, bool)) or has_bool_bound(v) for k, v in n.items())
    if isinstance(n, list):
        return any(has_bool_bound(x) for x in n)
    return False


bad = [n for n in pool if has_bool_bound(e.to_openai_tools([n], pool)[0]["function"]["parameters"])]
assert not bad, bad
print("7. draft-4 스키마 변환, 풀 508개에 불리언 경계값 없음: 통과")
print("\n전부 통과")
