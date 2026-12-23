"""02 MCP - LLM 연결: LLM을 MCP 서버에 연결해 도구를 고르게 한다.

01 step2의 Tool Calling 반복문과 같은 구조인데, 도구 목록과 실행을 MCP 서버에서 가져온다.
  1) 서버에서 도구 목록을 받는다 (list_tools)
  2) 그 목록을 OpenAI의 tools= 형식으로 바꿔 LLM에게 넘긴다  <- 여기가 Tool Calling
  3) LLM이 요청하면 서버에 실행을 시킨다 (call_tool)

질문을 일부러 도구 설명과 다른 표현으로도 물어, LLM이 뜻을 보고 제대로 고르는지 확인한다.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SERVER = Path(__file__).with_name("step2_server.py")


def to_openai_tools(mcp_tools) -> list[dict]:
    """MCP 도구 목록을 OpenAI Tool Calling 형식으로 바꾼다. 내용은 그대로이고 포장만 다르다."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


async def ask(session: ClientSession, tools: list[dict], question: str, max_rounds: int = 5):
    messages = [
        {"role": "system", "content": "도구 결과를 근거로 답하라. 근거가 없으면 모른다고 답하라."},
        {"role": "user", "content": question},
    ]
    for n in range(1, max_rounds + 1):
        res = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        msg = res.choices[0].message
        if not msg.tool_calls:  # 도구 요청이 없으면 최종 답변
            print(f"  최종 답변({n}바퀴째): {msg.content}")
            return
        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = await session.call_tool(call.function.name, args)  # 실행은 서버가 한다
            text = result.content[0].text
            print(f"  [{n}바퀴] LLM 요청: {call.function.name}({args})")
            print(f"         서버 결과: {text}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    print("  최대 반복 횟수에 도달해 중단했다")


QUESTIONS = [
    "휴가 신청 담당자가 누구야?",  # 01 step2와 같은 질문 (기준)
    "연차 내고 싶은데 누구한테 말해야 돼?",  # 데이터에는 '연차'가 없고 '휴가'만 있다
    "차량 배정은 어떻게 신청해?",  # '배차'를 다른 말로
    "신입 김신입 온보딩 어디까지 진행됐어?",  # '체크리스트 진행 상황'을 다른 말로
    "배차 담당자도 알려주고 배차 방법도 알려줘",  # 도구 두 개가 필요한 질문
    "오늘 점심 뭐 먹을까?",  # 도구가 필요 없음
    # 아래 3개는 앞 도구의 결과를 봐야 다음 도구의 입력값을 알 수 있어 여러 바퀴가 예상된다.
    "김신입이 아직 안 한 업무 중에 배차 담당자 연락처 알려줘",  # 체크리스트 -> 담당자 (2~3바퀴)
    "김신입이 아직 안 한 업무를 각각 어떻게 하는지 알려줘",  # 체크리스트 -> 문서 검색 여러 개 (3~4바퀴)
    "김신입이 아직 안 한 업무마다 방법과 담당자를 정리해줘",  # 체크리스트 -> 검색+담당자. 보안 담당자는 데이터에 없다 (3~5바퀴)
]


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            print("[서버가 알려 준 도구]", [t.name for t in listed.tools])
            tools = to_openai_tools(listed.tools)
            for q in QUESTIONS:
                print(f"\n[질문] {q}")
                await ask(session, tools, q)


if __name__ == "__main__":
    asyncio.run(main())


# ---------------------------------------------------------------------------
# 실행 결과 (모델: .env의 OPENAI_MODEL 설정값, 기본값 gpt-4o-mini / mcp 2.4 / 질문마다 1회 실행)
#
# [서버가 알려 준 도구] ['search_docs', 'get_checklist_status', 'get_mentor_contact']
#
# [질문] 휴가 신청 담당자가 누구야?
#   [1바퀴] LLM 요청: get_mentor_contact({'task': '휴가'})
#          서버 결과: 박인사 (내선 205)
#   최종 답변(2바퀴째): 휴가 신청 담당자는 박인사입니다. 내선 번호는 205입니다.
#
# [질문] 연차 내고 싶은데 누구한테 말해야 돼?
#   [1바퀴] LLM 요청: get_mentor_contact({'task': '휴가'})
#          서버 결과: 박인사 (내선 205)
#   최종 답변(2바퀴째): 연차를 내고 싶으시면 박인사님에게 말씀하시면 됩니다. 내선 번호는 205입니다.
#
# [질문] 차량 배정은 어떻게 신청해?
#   [1바퀴] LLM 요청: search_docs({'keyword': '차량 배정'})
#          서버 결과: 관련 문서를 찾지 못했습니다
#   최종 답변(2바퀴째): 차량 배정 신청 방법에 대한 정보를 찾을 수 없습니다. 다른 방법으로
#     문의하시거나, 해당 업무에 관련된 담당자에게 직접 문의해 보시기 바랍니다.
#
# [질문] 신입 김신입 온보딩 어디까지 진행됐어?
#   [1바퀴] LLM 요청: get_checklist_status({'newcomer_name': '김신입'})
#          서버 결과: 완료 3/5. 미완료: 배차 절차 실습, 보안 교육
#   최종 답변(2바퀴째): 김신입의 온보딩은 5개 항목 중 3항목이 완료되었고, 미완료된 항목은
#     배차 절차 실습과 보안 교육입니다.
#
# [질문] 배차 담당자도 알려주고 배차 방법도 알려줘
#   [1바퀴] LLM 요청: get_mentor_contact({'task': '배차'})
#          서버 결과: 이사수 (내선 101)
#   [1바퀴] LLM 요청: search_docs({'keyword': '배차'})
#          서버 결과: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.
#   최종 답변(2바퀴째): 배차 담당자는 이사수 (내선 101)입니다. 배차 방법은 오전 9시 전에
#     시스템에서 요청해야 하며, 팀장의 승인을 받아야 합니다.
#
# [질문] 오늘 점심 뭐 먹을까?
#   최종 답변(1바퀴째): 모르겠습니다. 점심 메뉴는 개인의 취향이나 다양한 요소에 따라 다르기
#     때문에 선택하기 어려워요. (이하 한식, 중식, 양식 중에서 선택해 보라는 제안)
#
# [질문] 김신입이 아직 안 한 업무 중에 배차 담당자 연락처 알려줘
#   [1바퀴] LLM 요청: get_checklist_status({'newcomer_name': '김신입'})
#          서버 결과: 완료 3/5. 미완료: 배차 절차 실습, 보안 교육
#   [1바퀴] LLM 요청: get_mentor_contact({'task': '배차'})
#          서버 결과: 이사수 (내선 101)
#   최종 답변(2바퀴째): 김신입은 아직 배차 절차 실습과 보안 교육을 완료하지 않았습니다.
#     배차 담당자의 연락처는 이사수 (내선 101)입니다.
#
# [질문] 김신입이 아직 안 한 업무를 각각 어떻게 하는지 알려줘
#   [1바퀴] LLM 요청: get_checklist_status({'newcomer_name': '김신입'})
#          서버 결과: 완료 3/5. 미완료: 배차 절차 실습, 보안 교육
#   [2바퀴] LLM 요청: search_docs({'keyword': '배차'})
#          서버 결과: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.
#   [2바퀴] LLM 요청: search_docs({'keyword': '보안'})
#          서버 결과: 보안 교육은 입사 첫 주에 온라인으로 이수해야 한다.
#   최종 답변(3바퀴째): 배차 절차 실습은 오전 9시 전에 시스템에서 요청하고 팀장 승인을
#     받아야 하고, 보안 교육은 입사 첫 주에 온라인으로 이수해야 한다는 내용 (목록 형태).
#
# [질문] 김신입이 아직 안 한 업무마다 방법과 담당자를 정리해줘
#   [1바퀴] LLM 요청: get_checklist_status({'newcomer_name': '김신입'})
#          서버 결과: 완료 3/5. 미완료: 배차 절차 실습, 보안 교육
#   [2바퀴] LLM 요청: search_docs({'keyword': '배차'})
#          서버 결과: 배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.
#   [2바퀴] LLM 요청: search_docs({'keyword': '보안'})
#          서버 결과: 보안 교육은 입사 첫 주에 온라인으로 이수해야 한다.
#   [3바퀴] LLM 요청: get_mentor_contact({'task': '배차'})
#          서버 결과: 이사수 (내선 101)
#   [3바퀴] LLM 요청: get_mentor_contact({'task': '보안'})
#          서버 결과: '보안' 담당 사수 정보가 없습니다
#   최종 답변(4바퀴째): 배차 절차 실습은 방법과 담당자(이사수, 내선 101)를 정리했고,
#     보안 교육은 방법을 정리한 뒤 담당자는 "정보가 없습니다. (담당 사수 없음)"이라고 적었다.
#     마지막 문단에서 "따로 담당자가 없어 교육 관련 문의는 회사의 인사팀이나 관련 부서에
#     직접 확인해야 할 것 같습니다"라고 덧붙였다.
#
# 관찰
# - 서버 코드에 name/description을 따로 적지 않았는데도 클라이언트는 도구 3개의 정보를
#   받았다. 서버가 함수 이름, docstring, 타입 힌트에서 만든 것이다.
# - "연차" 질문에서 LLM이 처음부터 task='휴가'로 바꿔 불렀다. 재시도가 필요 없었다. 다만
#   도구 설명에 "(예: 배차, 휴가)"라는 힌트가 있어서 쉬웠을 수 있고, 힌트를 뺀 경우는
#   시험하지 않았다.
# - 병렬 호출을 처음 확인했다. 한 바퀴에 도구 요청이 2개 온 경우가 있다(5번, 7번 질문).
# - 의존이 있는 흐름은 동작했다. 8번과 9번 질문은 체크리스트 결과를 본 뒤 그 항목으로
#   다음 도구를 불렀다(각각 3바퀴, 4바퀴).
# - 7번 질문은 질문 안에 이미 "배차"가 들어 있어 체크리스트 결과를 기다릴 필요가 없었다.
#   예상한 2~3바퀴 의존 흐름이 아니라 병렬 호출 한 번이었다. 질문 설계가 잘못됐다.
# - 실패한 곳 1: "차량 배정" 질문에서 search_docs('차량 배정')이 "찾지 못했습니다"를 받았는데
#   LLM이 '배차'로 다시 시도하지 않고 포기했다. search_docs는 키워드가 글자로 포함돼야
#   찾으므로, 놓치는 지점이 질문 단계에서 도구 안의 매칭 단계로 옮겨 온 것이다.
# - 실패한 곳 2: 9번 질문에서 도구 결과는 "정보가 없습니다"뿐인데, LLM이 "담당자가 없다"고
#   바꿔 말하고 근거 없는 "인사팀" 제안을 덧붙였다. 시스템 프롬프트("근거가 없으면 모른다고
#   답하라")가 있었는데도 일어났다. 6번(점심)에서도 "모르겠습니다" 뒤에 제안을 덧붙였다.
# - 한계: 도구 3개, 설명이 분명하고 데이터가 아주 작은 쉬운 조건이고 질문마다 1회 실행이다.
#   이 결과로 일반화할 수 없다. 도구 수를 늘리거나 설명 힌트를 빼거나 반복 실행하는
#   시험은 하지 않았다.
# ---------------------------------------------------------------------------
