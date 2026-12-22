"""MCP 서버: 도구 하나(get_mentor_contact)를 제공한다.

주의: stdio 방식에서는 표준출력(print)이 클라이언트와 주고받는 통신 채널이다.
서버 코드에서 print()를 쓰면 통신이 깨지므로 디버깅 출력은 하지 않는다.
"""
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("mentor-server")


# @mcp.tool()을 붙이면 이 함수가 MCP 도구로 등록된다.
# 함수 이름, 타입 힌트, docstring이 각각 도구 이름, 입력값 규격, 설명이 된다.
# Tool Calling에서 직접 쓰던 tools=[...] 목록을 이 데코레이터가 대신 만들어 준다.
@mcp.tool()
def get_mentor_contact(task: str) -> str:
    """업무 이름을 받아 담당 사수와 내선번호를 알려준다. 사수나 담당자를 물을 때 사용한다."""
    data = {"배차": "이사수 (내선 101)", "휴가": "박인사 (내선 205)"}
    return data.get(task, f"'{task}' 담당 사수 정보가 없습니다")


if __name__ == "__main__":
    mcp.run(transport="stdio")
