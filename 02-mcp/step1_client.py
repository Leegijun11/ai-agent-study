"""MCP 클라이언트: 서버를 실행해 연결하고, 도구 목록을 받아 호출한다.

LLM은 쓰지 않는다. 이 단계는 MCP의 주고받기(목록 요청 -> 도구 실행)만 확인한다.
앱이 서버에서 받은 이 목록을 LLM에게 tools=로 넘기면 Tool Calling이 된다.
"""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("step1_server.py")


async def main():
    # stdio 방식: 이 클라이언트가 서버 프로그램을 직접 실행하고 표준입출력으로 대화한다.
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()  # 연결 시작 인사

            # 1~2단계: 서버에 "도구 목록 줘"
            print("[서버가 알려 준 도구 목록]")
            tools = await session.list_tools()
            for tool in tools.tools:
                print(f"  이름: {tool.name}")
                print(f"  설명: {tool.description}")
                print(f"  입력값 규격: {tool.input_schema}")

            # 5단계: 도구 실행 요청 (원래는 LLM이 요청한 것을 앱이 대신 전달한다)
            for task in ["휴가", "점심"]:
                result = await session.call_tool("get_mentor_contact", {"task": task})
                print(f"\n[실행] get_mentor_contact(task={task!r})")
                print(f"  결과: {result.content[0].text}")


if __name__ == "__main__":
    asyncio.run(main())


# ---------------------------------------------------------------------------
# 실행 결과 (mcp 2.4 기준, 1회 실행, LLM 없음)
#
# [서버가 알려 준 도구 목록]
#   이름: get_mentor_contact
#   설명: 업무 이름을 받아 담당 사수와 내선번호를 알려준다. 사수나 담당자를 물을 때 사용한다.
#   입력값 규격: {'properties': {'task': {'type': 'string'}}, 'required': ['task'], 'type': 'object'}
#
# [실행] get_mentor_contact(task='휴가')
#   결과: 박인사 (내선 205)
#
# [실행] get_mentor_contact(task='점심')
#   결과: '점심' 담당 사수 정보가 없습니다
#
# 관찰
# - 클라이언트 코드에는 도구 목록을 쓴 곳이 없는데, 서버에 요청(list_tools)하자 도구의
#   이름, 설명, 입력값 규격이 돌아왔다. 설명은 서버 함수의 docstring과 같고, 입력값 규격은
#   함수의 타입 힌트(task: str)와 맞는다. 즉 @mcp.tool()이 Tool Calling에서 직접 쓰던
#   tools=[...] 목록을 대신 만들어 준 것으로 보인다.
# - 서버는 클라이언트가 실행했고, 도구 실행(call_tool)은 서버 쪽 프로세스에서 일어났다.
# - 데이터에 없는 값("점심")을 넣으면 함수가 안내 문구를 돌려줬다. 이 단계의 두 입력값은
#   내가 고정해 넣은 테스트 값이고, 실제로 LLM이 도구를 고르고 입력값을 만드는 부분은
#   아직 확인하지 않았다.
# ---------------------------------------------------------------------------
