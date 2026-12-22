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
