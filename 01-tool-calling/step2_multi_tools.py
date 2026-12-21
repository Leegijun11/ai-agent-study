"""01 Tool Calling - 응용: 도구 여러 개 중에서 LLM이 고르게 하기

같은 질문을 두 방식으로 푼다.
  A) 고정 흐름: 항상 문서 검색 -> 답변
  B) Tool Calling: LLM이 도구 3개 중 골라 부름 (0개일 수도, 여러 개일 수도 있음)
"""
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# 우리가 만든 함수 3개 (가짜 데이터)
# ---------------------------------------------------------------------------
DOCS = {
    "배차": "배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.",
    "휴가": "휴가는 사내 포털에서 3일 전까지 신청한다.",
    "보안": "보안 교육은 입사 첫 주에 온라인으로 이수해야 한다.",
}


def search_docs(keyword: str) -> str:
    found = [text for key, text in DOCS.items() if key in keyword]
    return "\n".join(found) if found else "관련 문서를 찾지 못했습니다"


def get_checklist_status(newcomer_name: str) -> str:
    data = {"김신입": "완료 3/5. 미완료: 배차 절차 실습, 보안 교육"}
    return data.get(newcomer_name, f"{newcomer_name}의 체크리스트 정보가 없습니다")


def get_mentor_contact(task: str) -> str:
    data = {"배차": "이사수 (내선 101)", "휴가": "박인사 (내선 205)"}
    return data.get(task, f"'{task}' 담당 사수 정보가 없습니다")


IMPLS = {
    "search_docs": search_docs,
    "get_checklist_status": get_checklist_status,
    "get_mentor_contact": get_mentor_contact,
}


# ---------------------------------------------------------------------------
# LLM에게 알려 줄 도구 설명 (무엇을 하는지 + 언제 쓰는지)
# ---------------------------------------------------------------------------
def tool(name: str, description: str, param: str, param_desc: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {param: {"type": "string", "description": param_desc}},
                "required": [param],
            },
        },
    }


tools = [
    tool(
        "search_docs",
        "인수인계 문서에서 업무 방법과 규정을 검색한다. 업무를 어떻게 하는지 물을 때 사용한다.",
        "keyword",
        "검색할 업무 이름 (예: 배차, 휴가, 보안)",
    ),
    tool(
        "get_checklist_status",
        "신입의 체크리스트 진행 상황을 조회한다. 진행 상황이나 남은 일을 물을 때 사용한다.",
        "newcomer_name",
        "신입 이름 (예: 김신입)",
    ),
    tool(
        "get_mentor_contact",
        "업무별 담당 사수와 연락처를 조회한다. 누구에게 물어봐야 하는지 물을 때 사용한다.",
        "task",
        "업무 이름 (예: 배차, 휴가)",
    ),
]


# ---------------------------------------------------------------------------
# A) 고정 흐름: 질문이 오면 무조건 문서 검색 -> 답변
# ---------------------------------------------------------------------------
def fixed_flow(question: str) -> None:
    print("  [A 고정 흐름]")
    docs = search_docs(question)
    print(f"    문서 검색 결과: {docs}")
    messages = [
        {"role": "system", "content": "아래 문서를 근거로만 답하라. 문서에 없으면 모른다고 답하라."},
        {"role": "user", "content": f"문서:\n{docs}\n\n질문: {question}"},
    ]
    res = client.chat.completions.create(model=MODEL, messages=messages)
    print(f"    최종 답변: {res.choices[0].message.content}")


# ---------------------------------------------------------------------------
# B) Tool Calling: LLM이 도구를 골라 부른다. 필요한 만큼 반복한다.
# ---------------------------------------------------------------------------
def tool_calling(question: str, max_rounds: int = 5) -> None:
    print("  [B Tool Calling]")
    messages = [
        {"role": "system", "content": "도구 결과를 근거로 답하라. 근거가 없으면 모른다고 답하라."},
        {"role": "user", "content": question},
    ]
    called = []
    for _ in range(max_rounds):
        res = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        msg = res.choices[0].message
        if not msg.tool_calls:  # 더 부를 도구가 없으면 최종 답변
            print(f"    부른 도구: {called if called else '없음'}")
            print(f"    최종 답변: {msg.content}")
            return
        messages.append(msg)
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            called.append((name, args))
            impl = IMPLS.get(name)
            result = impl(**args) if impl else "알 수 없는 도구입니다"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    print(f"    부른 도구: {called}")
    print("    최대 반복 횟수에 도달해 중단했다")


QUESTIONS = [
    "배차는 어떻게 해?",  # 문서 검색이 필요
    "김신입 체크리스트 어디까지 했어?",  # 체크리스트 조회가 필요
    "휴가 신청 담당자가 누구야?",  # 사수 조회가 필요
    "오늘 점심 뭐 먹을까?",  # 도구가 필요 없음
]

if __name__ == "__main__":
    for q in QUESTIONS:
        print(f"\n[질문] {q}")
        fixed_flow(q)
        tool_calling(q)


# ---------------------------------------------------------------------------
# 실행 결과 (모델: gpt-4o-mini 기본값, 각 질문 1회 실행)
# A = 고정 흐름(항상 문서 검색 후 답변), B = Tool Calling(LLM이 도구를 고름)
#
# [질문] 배차는 어떻게 해?
#   A: 문서 검색 결과: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.
#      최종 답변: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 합니다.
#   B: 부른 도구: [('search_docs', {'keyword': '배차'})]
#      최종 답변: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 합니다.
#
# [질문] 김신입 체크리스트 어디까지 했어?
#   A: 문서 검색 결과: 관련 문서를 찾지 못했습니다
#      최종 답변: 모른다.
#   B: 부른 도구: [('get_checklist_status', {'newcomer_name': '김신입'})]
#      최종 답변: 김신입의 체크리스트 진행 상황은 5개 중 3개가 완료되었습니다.
#                 미완료된 항목은 배차 절차 실습과 보안 교육입니다.
#
# [질문] 휴가 신청 담당자가 누구야?
#   A: 문서 검색 결과: 휴가는 사내 포털에서 3일 전까지 신청한다.
#      최종 답변: 모른다.
#   B: 부른 도구: [('get_mentor_contact', {'task': '휴가'})]
#      최종 답변: 휴가 신청 담당자는 박인사입니다. (내선 205)
#
# [질문] 오늘 점심 뭐 먹을까?
#   A: 문서 검색 결과: 관련 문서를 찾지 못했습니다
#      최종 답변: 모른다고 답하겠습니다.
#   B: 부른 도구: 없음
#      최종 답변: 모르겠습니다.
#
# 관찰
# - 문서 검색 하나로 풀리는 질문(배차)은 A와 B의 답이 같았다.
# - 다른 도구가 필요한 질문(체크리스트, 담당자)은 A가 "모른다"고 답했고, B는 LLM이
#   질문에 맞는 도구(get_checklist_status, get_mentor_contact)를 골라 답했다.
#   A는 항상 문서 검색만 하므로 다른 도구의 데이터에는 닿지 못한다.
# - 도구가 필요 없는 질문(점심)은 B가 도구를 부르지 않았다.
# - 이 4개 질문은 도구마다 한 번씩 필요하도록 내가 골랐고, 도구는 가짜 데이터이며
#   각 질문 1회 실행이다. B가 항상 낫다는 결론은 아니다. 질문이 늘 문서 검색뿐이라면
#   A가 더 단순하고 호출 횟수도 적다.
# ---------------------------------------------------------------------------
