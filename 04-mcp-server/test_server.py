"""서버와 도구의 무료 시험 (LLM 호출 없음). 실행: python test_server.py
말뭉치(HERB_DIR)가 있어야 한다. 데이터는 저장소에 없다."""
import asyncio
import os
import sys
from pathlib import Path

from corpus import Corpus
from tools import SET_A, SET_B, make_tools

HERE = Path(__file__).parent
PRODUCT = "SearchFlow"
passed = 0


def check(cond: bool, label: str):
    global passed
    if not cond:
        raise AssertionError(label)
    passed += 1
    print(f"ok  {label}")


def by_name(tools):
    return {name: fn for name, fn, _ in tools}


def test_tool_sets(c: Corpus):
    b, _ = make_tools(c, "B")
    a, _ = make_tools(c, "A")
    check(len(b) == 7 and [n for n, _, _ in b] == SET_B, "세트 B는 도구 7개")
    check(len(a) == 11 and [n for n, _, _ in a] == SET_A, "세트 A는 도구 11개")
    basic, _ = make_tools(c, "B", "basic")
    avoid, _ = make_tools(c, "B", "avoid")
    check(all(len(x[2]) >= len(y[2]) for x, y in zip(avoid, basic)) and avoid[0][2] != basic[0][2],
          "avoid 변형은 기본 설명에 문장을 더한다")
    check(avoid[6][2] == basic[6][2], "submit_answer 설명은 변형과 무관")
    a_avoid, _ = make_tools(c, "A", "avoid")
    check([d for _, _, d in a_avoid] == [d for _, _, d in a], "세트 A에는 avoid를 적용하지 않는다")


def test_no_forbidden_fields(c: Corpus):
    check(not hasattr(c, "team") and not hasattr(c, "customers"), "team/customers를 들고 있지 않다")


def test_results(c: Corpus):
    t = by_name(make_tools(c, "B")[0])
    msg = c.messages[0]
    out = t["search_slack"]("deployment")
    check("matches" in out and "develop-" in out, "search_slack이 결과를 돌려준다")
    out = t["search_slack"]("deployment", channel="no-such-channel")
    check(out == "No matching Slack messages.", "없는 채널은 빈 결과 문장")
    out = t["read_slack_day"](msg["channel"], msg["date"])
    check(msg["text"][:20] in out, "read_slack_day가 그날 대화를 읽는다")
    check("No messages" in t["read_slack_day"]("x", "2000-01-01"), "없는 날은 안내 문장")
    out = t["list_prs"](status="open")
    check("open" in out and "found" in out, "list_prs 상태 필터")
    p = c.list_prs(status="merged")[0]
    check(p["title"] in t["get_pr"](p["link"]), "get_pr가 링크로 찾는다")
    check("No pull request" in t["get_pr"]("zzz"), "없는 PR 안내")
    out = t["list_records"]("documents")
    check("Market Research" in out or "Product" in out, "list_records 문서 목록")
    rid = c.list_records("documents")[0]["id"]
    check("author" in t["get_record"](rid), "get_record가 문서를 읽는다")
    check("No record" in t["get_record"]("zzz"), "없는 레코드 안내")


def test_truncation_and_paging(c: Corpus):
    small = by_name(make_tools(c, "B", max_chars=300)[0])
    out = small["list_prs"]()
    check("truncated" in out and len(out) < 450, "max_chars로 결과를 자르고 알려 준다")
    big = by_name(make_tools(c, "B", max_chars=100000)[0])
    check("page 1 of" in big["list_prs"]() and "page 2" in big["list_prs"](page=2), "목록 도구는 쪽으로 나뉜다")
    rid = max(c.list_records("meetings"), key=lambda r: len(r["text"]))["id"]
    mid = by_name(make_tools(c, "B", max_chars=500)[0])
    check("use offset=" in mid["get_record"](rid), "긴 문서는 offset 안내를 붙인다")


def test_submit(c: Corpus):
    tools, answers = make_tools(c, "B")
    by_name(tools)["submit_answer"](["eid_1"], ["x"], True)
    check(answers == [{"values": ["eid_1"], "evidence_ids": ["x"], "answerable": True}], "submit_answer가 답을 기록한다")


def test_overlap_tools(c: Corpus):
    t = by_name(make_tools(c, "A")[0])
    check("matches" in t["find_messages"]("deployment"), "find_messages는 search_slack과 겹친다")
    check("Slack:" in t["search_all"]("deployment"), "search_all은 전체 검색")
    check("found" in t["find_pr_by_topic"]("search"), "find_pr_by_topic은 list_prs와 겹친다")


def test_count_by(c: Corpus):
    tools, _ = make_tools(c, "B", extras=("count_by",))
    check(len(tools) == 8 and tools[-1][0] == "count_by", "extras=count_by면 도구가 8개")
    check(len(make_tools(c, "B")[0]) == 7, "extras가 없으면 그대로 7개")
    t = by_name(tools)
    out = t["count_by"]("slack", "author")
    check(str(len(c.messages)) in out.split()[0], "count_by: 조건이 없으면 전체 메시지 수")
    out = t["count_by"]("prs", "status")
    total = len(c.prs)
    check(out.startswith(f"{total} records"), "count_by: PR 상태별 합이 전체 PR 수")
    check(t["count_by"]("prs", "channel").startswith("For prs"), "count_by: 잘못된 group_by 안내")
    open_n = len([p for p in c.prs if c.pr_status(p) == "open"])
    check(t["count_by"]("prs", "author", status="open").startswith(f"{open_n} records"), "count_by: status 필터")
    check(t["count_by"]("slack", "channel", query="zzzznotaword").startswith("0 records"), "count_by: AND 검색어가 없으면 0건")


async def stdio_smoke():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    env = {**os.environ, "PRODUCT": PRODUCT, "TOOLSET": "B", "PYTHONIOENCODING": "utf-8"}
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "server.py")], env=env, cwd=str(HERE))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            listed = (await session.list_tools()).tools
            check([t.name for t in listed] == SET_B, "stdio: 도구 목록이 세트 B")
            check(all(t.input_schema.get("properties") is not None for t in listed), "stdio: 입력 규격이 있다")
            res = await session.call_tool("list_prs", {"status": "open"})
            text = res.content[0].text
            check("found" in text and not res.is_error, "stdio: list_prs 호출")
            res = await session.call_tool("submit_answer", {"values": [], "answerable": False})
            check(res.content[0].text == "Answer recorded.", "stdio: submit_answer 호출")


if __name__ == "__main__":
    corpus = Corpus(PRODUCT)
    for fn in (test_tool_sets, test_no_forbidden_fields, test_results, test_truncation_and_paging,
               test_submit, test_overlap_tools, test_count_by):
        fn(corpus)
    asyncio.run(stdio_smoke())
    print(f"\n{passed}개 통과")
