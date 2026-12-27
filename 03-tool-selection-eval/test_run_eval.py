"""run_eval.py를 가짜 LLM으로 시험한다 (API 호출·키 없음).

가짜 LLM은 문제의 정답을 알고 있어 (1) 정답대로 부르거나 (2) 일부러 틀리게 부르거나 (3) 오류를 낸다.
하네스가 기대한 정답률을 내는지, 오류를 틀림으로 세지 않는지, 변환된 도구가 형식에 맞는지 본다.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import run_eval
from test_grader import perfect_calls

HERE = Path(__file__).parent


def fake_message(calls):
    tcs = [NS(function=NS(name=c["name"].replace(".", "_"), arguments=json.dumps(c["arguments"]))) for c in calls]
    return NS(tool_calls=tcs or None)


class FakeClient:
    """메시지 내용으로 문제를 찾아 정답을 안다. mode: perfect / wrong / error / always_call"""

    def __init__(self, items, mode):
        self.by_tool = {}
        for it in items:
            self.by_tool[self.key(it["question"][0], [f["name"].replace(".", "_") for f in it["function"]])] = it
        self.mode = mode
        self.chat = NS(completions=NS(create=self.create))
        self.n = 0

    @staticmethod
    def key(messages, tool_names):
        """같은 메시지가 여러 문제에 나오므로(live_multiple 12묶음) 도구 이름도 함께 키로 쓴다."""
        return json.dumps([messages, sorted(tool_names)], sort_keys=True)

    def create(self, **kw):
        self.n += 1
        assert kw["temperature"] == 0 and kw["tools"] and kw["messages"]
        for t in kw["tools"]:  # OpenAI 이름 규칙
            assert __import__("re").fullmatch(r"[A-Za-z0-9_-]{1,64}", t["function"]["name"]), t["function"]["name"]
        if self.mode == "error":
            raise RuntimeError("fake api error")
        item = self.by_tool[self.key(kw["messages"], [t["function"]["name"] for t in kw["tools"]])]
        if self.mode == "perfect":
            calls = perfect_calls(item["gold"])
        elif self.mode == "always_call":  # irrelevance에서도 첫 도구를 부름
            calls = [{"name": item["function"][0]["name"], "arguments": {}}]
        else:
            calls = []
        return NS(choices=[NS(message=fake_message(calls))], usage=NS(prompt_tokens=100, completion_tokens=10))


def check_schema(node, path=""):
    """변환 뒤에는 BFCL 전용 타입(dict, float, tuple, any)이 남아 있으면 안 된다."""
    if isinstance(node, dict):
        t = node.get("type")
        assert t not in ("dict", "float", "tuple", "any"), (path, t)
        if t == "array":
            assert "items" in node, path
        for k, v in node.items():
            check_schema(v, f"{path}/{k}")
    elif isinstance(node, list):
        for v in node:
            check_schema(v, path)


def run(mode, cats, n):
    all_items = [i for c in cats for i in run_eval.load_category(HERE / "data", c)]
    client = FakeClient(all_items, mode)
    with tempfile.TemporaryDirectory() as tmp:
        run_eval.HERE = Path(tmp)
        sys.argv = ["run_eval.py", "--data", str(HERE / "data"), "--categories", *cats, "--n", str(n), "--name", "t"]
        run_eval.main(client=client)
        rows = [json.loads(l) for l in (Path(tmp) / "results" / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    run_eval.HERE = HERE
    return rows, client


def main():
    # 1) 변환: 시험에 쓰는 모든 범주(live 포함)의 모든 도구 정의가 검사를 통과해야 한다
    for cat in ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance",
                "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance"]:
        for it in run_eval.load_category(HERE / "data", cat):
            tools, name_map = run_eval.to_openai_tools(it["function"])
            for t in tools:
                assert t["function"]["parameters"]["type"] == "object", (cat, it["id"])
                check_schema(t["function"]["parameters"], it["id"])
            assert len(name_map) == len(tools), (cat, it["id"], "도구 이름이 변환 뒤 겹침")
    print("변환 검사 통과")

    # 2) 표본 고정: 같은 seed면 같은 문제, n이 작으면 큰 쪽의 부분집합
    items = run_eval.load_category(HERE / "data", "multiple")
    a, b = run_eval.sample(items, "multiple", 50, 0), run_eval.sample(items, "multiple", 6, 0)
    assert [x["id"] for x in a[:6]] == [x["id"] for x in b]
    assert [x["id"] for x in run_eval.sample(items, "multiple", 50, 0)] == [x["id"] for x in a]
    assert [x["id"] for x in run_eval.sample(items, "multiple", 50, 1)] != [x["id"] for x in a]
    print("표본 고정 통과")

    # 3) 정답 그대로 / 호출 안 함 / 항상 호출 / 오류
    cats = ["simple", "parallel", "irrelevance", "live_multiple", "live_irrelevance"]
    rows, c = run("perfect", cats, 5)
    ok = {cat: sum(r["correct"] for r in rows if r["category"] == cat) for cat in cats}
    assert ok == {"simple": 5, "parallel": 5, "irrelevance": 5, "live_multiple": 5, "live_irrelevance": 5}, ok  # 정답이 [](호출 금지)인 irrelevance는 호출 안 하는 게 정답
    print("정답대로 호출 통과", ok)
    rows, _ = run("wrong", cats, 5)
    ok = {cat: sum(r["correct"] for r in rows if r["category"] == cat) for cat in cats}
    assert ok == {"simple": 0, "parallel": 0, "irrelevance": 5, "live_multiple": 0, "live_irrelevance": 5}, ok  # 아무것도 안 부르면 irrelevance만 맞음
    print("호출 안 함 통과", ok)
    rows, _ = run("always_call", ["irrelevance"], 5)
    assert sum(r["correct"] for r in rows) == 0
    rows, _ = run("error", cats, 5)
    assert all(r["error"] and not r["correct"] for r in rows) and len(rows) == 25
    print("오류 처리 통과 (오류는 error에 기록, 정답률 분모에서 제외)")


if __name__ == "__main__":
    main()
