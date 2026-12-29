"""04의 MCP 서버. Tellus 말뭉치 한 제품을 읽기 전용 도구로 보여 준다.

환경변수 (서버를 띄우는 쪽이 정한다. LLM 인자가 아니다)
  PRODUCT       제품 이름 (필수. 예: SearchFlow)
  TOOLSET       B(독립 7개, 기본) 또는 A(겹침 11개)
  DESC_VARIANT  basic(기본) 또는 avoid ("이럴 때는 쓰지 않는다" 문장 추가, 세트 B에서만)
  TOOL_MAX_CHARS 도구 결과를 자르는 글자 수 (기본 4000)
  HERB_DIR      말뭉치 위치 (기본 04-mcp-server/data/herb)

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
    )
    server = MCPServer(f"tellus-{product}")
    for name, fn, description in tools:
        server.add_tool(fn, name=name, description=description)

    # 도구 말고 MCP의 다른 두 가지: 자료(resource)와 질문 틀(prompt)
    def read_record(record_id: str) -> str:
        r = corpus.get_record(record_id)
        return r["text"] if r else f"No record with id '{record_id}'."

    server.resource("tellus://record/{record_id}", name="record",
                    description="Full text of one document, meeting transcript or URL record by its id.")(read_record)

    def review_document(record_id: str, role: str = "Product Manager") -> str:
        return (f"Read the record '{record_id}' of {product} with the tools, then list the three most important "
                f"improvements a {role} would suggest. Quote the sentences you rely on.")

    server.prompt(name="review_document",
                  description="A ready-made request: review one document from a given role's point of view.")(review_document)
    return server, answers


if __name__ == "__main__":
    server, _ = build_server()
    server.run(transport="stdio")
