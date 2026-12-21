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


# ---------------------------------------------------------------------------
# 실행 결과 (모델: gpt-4o-mini 기본값, 각 질문 1회 실행)
#
# [질문] 서울 날씨 어때?
# [LLM의 요청] get_weather({'city': '서울'})
# [코드가 실행한 결과] 맑음, 3도
# [최종 답변] 서울의 날씨는 맑고 기온은 3도입니다.
#
# [질문] 파이썬이 뭐야?
# [LLM] 도구 없이 바로 답변: 파이썬(Python)은 고급 프로그래밍 언어로, 1991년 귀도 반 로섬(Guido van Rossum)에 의해 처음 발표되었습니다. 파이썬은 명확하고 간결한 문법을 가지고 있어 배우기 쉽고, 코드의 가독성이 높아 다양한 분야에서 널리 사용됩니다.
#
# 주요 특징으로는:
#
# 1. **쉬운 문법**: 파이썬은 문법이 간단하고 논리적이어서 초보자들이 배우기에 적합합니다.
# 2. **객체 지향 프로그램**: 파이썬은 객체 지향 프로그래밍 패러다임을 지원하며, 재사용 가능한 코드를 작성할 수 있습니다.
# 3. **다양한 라이브러리**: 데이터 분석, 웹 개발, 인공지능, 과학 계산 등 다양한 분야에서 사용할 수 있는 많은 라이브러리와 프레임워크가 있습니다.
# 4. **플랫폼 독립성**: 파이썬은 거의 모든 운영 체제에서 실행될 수 있으며, 이는 이식성을 높여줍니다.
# 5. **커뮤니티 지원**: 방대한 커뮤니티가 있어 도움이 필요할 때 유용한 자료와 지원을 얻을 수 있습니다.
# 이러한 이유로 파이썬은 분야를 불문하고 많은 개발자와 기업에서 선호하는 언어입니다.
#
# [질문] 도쿄는 날씨 어때?
# [LLM의 요청] get_weather({'city': '도쿄'})
# [코드가 실행한 결과] 도쿄의 날씨 정보가 없습니다
# [최종 답변] 도쿄의 현재 날씨 정보를 제공할 수 없습니다. 다른 도시의 날씨를 알고 싶으신가요?
#
# 관찰
# - 도구가 필요한 질문(서울)은 LLM이 get_weather 호출을 요청했고, 실행은 코드가 했다.
# - 도구가 필요 없는 질문(파이썬)은 도구 없이 바로 답했다.
# - 데이터에 없는 도시(도쿄)는 도구 결과가 "정보가 없습니다"였고, LLM은 지어내지 않고
#   제공할 수 없다고 답했다. 도구 결과 문구가 분명했기 때문일 수 있으며, 1회 실행이라
#   다른 결과 문구나 다른 모델까지 일반화할 수는 없다.
# ---------------------------------------------------------------------------
