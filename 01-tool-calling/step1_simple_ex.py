"""01 Tool Calling - 2단계: 함수 하나를 LLM이 부르게 만들기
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

def get_weather(city: str) -> str:
    data = {"서울": "맑음, 3도", "부산": "흐림, 8도", "제주": "비, 10도"}
    return data.get(city, f"{city}의 날씨 정보가 없습니다")


# LLM에게 알려 줄 도구 설명. LLM은 이 글만 읽고 쓸지 말지 판단한다.
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "도시 이름을 받아 현재 날씨를 알려준다. 날씨나 기온을 물을 때 사용한다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "날씨를 알고 싶은 도시 이름 (예: 서울)"}
                },
                "required": ["city"],
            },
        },
    }
]


def ask(question: str) -> None:
    print(f"\n[질문] {question}")
    messages = [{"role": "user", "content": question}]

    # ③ 1차 호출: 질문 + 도구 목록을 보낸다.
    first = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    msg = first.choices[0].message

    # LLM이 도구가 필요 없다고 판단하면 tool_calls가 비어 있고, 그냥 답한다.
    if not msg.tool_calls:
        print("[LLM] 도구 없이 바로 답변:", msg.content)
        return

    # ④ LLM의 요청을 받아 우리 코드가 직접 실행한다.
    messages.append(msg)  # LLM이 한 요청을 대화 기록에 남긴다
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        print(f"[LLM의 요청] {call.function.name}({args})")
        if call.function.name == "get_weather":
            result = get_weather(**args)
        else:
            result = "알 수 없는 도구입니다"
        print(f"[코드가 실행한 결과] {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # ⑤ 2차 호출: 실행 결과를 돌려주고 최종 답변을 받는다.
    second = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    print("[최종 답변]", second.choices[0].message.content)


if __name__ == "__main__":
    ask("서울 날씨 어때?")  # 도구가 필요한 질문
    ask("파이썬이 뭐야?")  # 도구가 필요 없는 질문
    ask("도쿄는 날씨 어때?")  # 도구는 필요하지만 데이터에 없는 도시
