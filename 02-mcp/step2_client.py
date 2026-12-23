"""02 MCP - 응용: LLM을 MCP 서버에 연결해 도구를 고르게 한다.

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
