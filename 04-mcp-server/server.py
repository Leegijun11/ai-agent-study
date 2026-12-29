"""04의 MCP 서버. Tellus 말뭉치 한 제품을 읽기 전용 도구로 보여 준다.

환경변수 (서버를 띄우는 쪽이 정한다. LLM 인자가 아니다)
  PRODUCT       제품 이름 (필수. 예: SearchFlow)
  TOOLSET       B(독립 7개, 기본) 또는 A(겹침 11개)
  DESC_VARIANT  basic(기본) 또는 avoid ("이럴 때는 쓰지 않는다" 문장 추가, 세트 B에서만)
  EXTRA_TOOLS   추가 도구 이름 (쉼표로 구분, 수정 1차: count_by)
  TOOL_MAX_CHARS 도구 결과를 자르는 글자 수 (기본 4000)
  HERB_DIR      말뭉치 위치 (기본 ../Tellus/data/herb)

주의: stdio에서는 표준출력이 통신 채널이라 print()를 쓰지 않는다.
"""
import os

from mcp.server.mcpserver import MCPServer

from corpus import Corpus
from tools import make_tools


def build_server() -> tuple[MCPServer, list[dict]]:
    product = os.environ.get("PRODUCT")
    if not product:
        raise SystemExit("PRODUCT 환경변수가 필요합니다 (예: PRODUCT=SearchFlow)")
    corpus = Corpus(product)
    tools, answers = make_tools(
        corpus,
        toolset=os.environ.get("TOOLSET", "B"),
        variant=os.environ.get("DESC_VARIANT", "basic"),
        max_chars=int(os.environ.get("TOOL_MAX_CHARS", "4000")),
        extras=tuple(x for x in os.environ.get("EXTRA_TOOLS", "").split(",") if x),
    )
    server = MCPServer(f"tellus-{product}")
    for name, fn, description in tools:
        server.add_tool(fn, name=name, description=description)
    return server, answers


if __name__ == "__main__":
    server, _ = build_server()
    server.run(transport="stdio")
