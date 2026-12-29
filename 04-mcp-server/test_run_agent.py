"""실행기와 채점기의 무료 시험: 가짜 모델이 정해진 대로 도구를 부른다 (API 호출 없음). 실행: python test_run_agent.py"""
import asyncio
import json
from types import SimpleNamespace as NS

import run_agent
import scorer

passed = 0


def check(cond, label):
    global passed
    if not cond:
        raise AssertionError(label)
    passed += 1
    print(f"ok  {label}")


def reply(content=None, calls=(), usage=(100, 10)):
    tc = [NS(id=f"c{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls)] or None
    return NS(choices=[NS(message=NS(content=content, tool_calls=tc))], usage=NS(prompt_tokens=usage[0], completion_tokens=usage[1]))


class FakeClient:
    """질문 문장에 따라 정해진 행동을 한다. 요청 내용도 기록한다."""
    def __init__(self, gold):
        self.gold, self.requests = gold, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.requests.append(kw)
        msgs = kw["messages"]
        question = msgs[1]["content"]
        done_calls = sum(m["role"] == "tool" for m in msgs)
        row = next(q for q in self.gold if q["question"] == question)
        if row["type"] == "general":
            return reply("Answer in text.")
        if row["type"] == "pr":
            if done_calls == 0:
                return reply(calls=[("list_prs", {"status": "open"})])
            return reply(calls=[("submit_answer", {"values": row["gold_values"], "answerable": True})])
        if row["type"] == "person":  # 일부러 틀린 값을 낸다
            return reply(calls=[("submit_answer", {"values": ["eid_wrong"], "answerable": True})])
        if row["type"] == "unanswerable":
            return reply(calls=[("submit_answer", {"values": [], "answerable": False})])
        return reply(calls=[("nonexistent_tool", {})] if done_calls == 0 else [("list_prs", {})])  # 단계 초과 시험


async def main():
    gold = list(scorer.load_gold().values())
    pick = {}
    for q in gold:
        pick.setdefault(q["type"], q)
    questions = [pick[t] for t in ("general", "pr", "person", "unanswerable", "url")]
    client = FakeClient(gold)
    args = run_agent.parse_args(["--condition", "C3", "--max-steps", "3"])
    rows = [await run_agent.run_question(client, "gpt-6-luna", q, "C3", args) for q in questions]
    by = {r["type"]: r for r in rows}

    check(by["general"]["calls"] == [] and by["general"]["final_text"] == "Answer in text.", "일반 질문: 도구 호출 없음")
    check([c["name"] for c in by["pr"]["calls"]] == ["list_prs", "submit_answer"], "pr: 조회 뒤 제출")
    check(by["pr"]["submit"]["values"] == pick["pr"]["gold_values"], "제출 값을 기록한다")
    check(by["unanswerable"]["submit"]["answerable"] is False, "unanswerable: 거절 제출")
    check(by["url"]["hit_step_limit"] and by["url"]["submit"] is None, "제출 없이 계속 부르면 단계 초과로 기록")
    check(by["url"]["calls"][0]["error"], "없는 도구를 부르면 오류로 기록되고 루프는 계속된다")
    check(rows[0]["usage"] == {"in": 100, "out": 10}, "토큰 사용량 합산")
    first = client.requests[0]
    check(first["temperature"] == 0 and first["reasoning_effort"] == "none", "요청에 temperature=0, reasoning_effort=none")
    check(len(first["tools"]) == 7 and "id" not in first["messages"][1]["content"], "C3는 도구 7개, 모델은 질문 문장만 본다")
    c3 = {t["function"]["name"]: t["function"]["description"] for t in first["tools"]}
    check("Do not use it" in c3["list_prs"], "C3 설명에 '쓰지 않는 경우'가 있다")

    args3 = run_agent.parse_args(["--condition", "C2", "--fixes", "123", "--max-steps", "2"])
    client3 = FakeClient(gold)
    row3 = await run_agent.run_question(client3, "gpt-6-luna", pick["pr"], "C2", args3)
    names3 = [t["function"]["name"] for t in client3.requests[0]["tools"]]
    check(len(names3) == 8 and "count_by" in names3, "fixes=3이면 모델이 count_by를 본다")
    check("answerable=false" in client3.requests[0]["messages"][0]["content"], "fixes=1이면 시스템 프롬프트에 지침")
    check(row3["condition"] == "C2+F123", "기록에 수정 표시")

    graded = {r["type"]: scorer.grade(r, pick[r["type"]]) for r in rows}
    check(graded["general"]["correct"], "채점: 일반 질문은 호출이 없으면 맞다")
    check(graded["pr"]["correct"] and graded["pr"]["tp"] == len(pick["pr"]["gold_values"]), "채점: pr 값 일치")
    check(not graded["person"]["correct"] and graded["person"]["fp"] == 1, "채점: 틀린 값은 오답")
    check(graded["unanswerable"]["correct"], "채점: unanswerable은 거절이 정답")
    check(not graded["url"]["correct"], "채점: 제출 없음은 오답")
    s = scorer.summarize(rows, {q["id"]: q for q in gold})
    check(s["general_called"] == (0, 1) and s["step_limit"] == 1, "요약: 일반 호출 수, 단계 초과 수")
    check(s["cost"] is not None and s["cost"] > 0, "요약: 비용 계산")


check("answerable=false" in run_agent.system_prompt("1") and "Revert PR" in run_agent.system_prompt("2"), "수정 지침이 프롬프트에 붙는다")
check(run_agent.system_prompt("") == run_agent.SYSTEM_PROMPT, "수정이 없으면 프롬프트는 그대로")
check(scorer.norm("EID_ab-12!") == "eidab12", "정규화: 소문자 + 문장부호 제거")
check(scorer.mcnemar_exact(0, 0) == 1.0 and abs(scorer.mcnemar_exact(8, 1) - 0.0391) < 1e-3, "McNemar 정확 검정 (8 vs 1 -> p≈0.039)")
check(abs(scorer.mcnemar_exact(12, 3) - 0.0352) < 1e-3, "McNemar (12 vs 3 -> p≈0.035)")
asyncio.run(main())
print(f"\n{passed}개 통과")
