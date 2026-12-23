"""MCP 서버: 01-tool-calling/step2의 도구 3개를 MCP 서버로 옮긴 것 (가짜 데이터, 내용은 같다).

주의: stdio 방식에서는 print()를 쓰면 통신이 깨진다.
"""
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("handover-server")

DOCS = {
    "배차": "배차는 오전 9시 전에 시스템에서 요청하고, 팀장 승인을 받아야 한다.",
    "휴가": "휴가는 사내 포털에서 3일 전까지 신청한다.",
    "보안": "보안 교육은 입사 첫 주에 온라인으로 이수해야 한다.",
}


# 도구 설명은 docstring이 된다. 01 step2에서 tools=[...]에 쓰던 설명과 같은 문장이다.
@mcp.tool()
def search_docs(keyword: str) -> str:
    """인수인계 문서에서 업무 방법과 규정을 검색한다. 업무를 어떻게 하는지 물을 때 사용한다.
    keyword: 검색할 업무 이름 (예: 배차, 휴가, 보안)
    """
    found = [text for key, text in DOCS.items() if key in keyword]
    return "\n".join(found) if found else "관련 문서를 찾지 못했습니다"


@mcp.tool()
def get_checklist_status(newcomer_name: str) -> str:
    """신입의 체크리스트 진행 상황을 조회한다. 진행 상황이나 남은 일을 물을 때 사용한다.
    newcomer_name: 신입 이름 (예: 김신입)
    """
    data = {"김신입": "완료 3/5. 미완료: 배차 절차 실습, 보안 교육"}
    return data.get(newcomer_name, f"{newcomer_name}의 체크리스트 정보가 없습니다")


@mcp.tool()
def get_mentor_contact(task: str) -> str:
    """업무별 담당 사수와 연락처를 조회한다. 누구에게 물어봐야 하는지 물을 때 사용한다.
    task: 업무 이름 (예: 배차, 휴가)
    """
    data = {"배차": "이사수 (내선 101)", "휴가": "박인사 (내선 205)"}
    return data.get(task, f"'{task}' 담당 사수 정보가 없습니다")


if __name__ == "__main__":
    mcp.run(transport="stdio")
