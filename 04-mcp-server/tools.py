"""MCP 도구 정의. 서버(server.py)와 시험(test_server.py)이 함께 쓴다.

도구 세트
- B (독립, 7개): 하는 일이 서로 겹치지 않는다.
- A (겹침, 11개): B에 기능이 겹치는 도구 4개를 더한다.
설명 변형
- basic: 기본 설명
- avoid: 기본 설명 + "이럴 때는 쓰지 않는다" (조건 C3, 세트 B에서만 쓴다)

도구 이름, 설명, 결과 문장은 영어다(질문과 모델이 영어이기 때문). 주석은 한국어다.
도구 결과는 max_chars로 자른다(비용과 컨텍스트 때문). 잘리면 잘렸다고 알려 준다.
"""
from typing import Callable, Literal

from corpus import Corpus

PAGE = 15  # 목록 도구의 한 페이지 줄 수
Status = Literal["open", "merged", "closed_unmerged"]
Kind = Literal["documents", "meetings", "urls"]

# 도구 이름 -> (기본 설명, "쓰지 않는 경우" 문장)
DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "search_slack": (
        "Search the Slack messages of this product by keywords. Optional filters: channel name and date "
        "(YYYY-MM-DD). Returns the best matches with id, channel, date, author and a text snippet. "
        "To read a whole day of conversation, use read_slack_day.",
        "Do not use it for general knowledge questions, or for questions about pull requests, documents, "
        "meetings or URLs.",
    ),
    "read_slack_day": (
        "Read all Slack messages of one channel on one date (YYYY-MM-DD), in order. "
        "Channel names and dates come from search_slack results.",
        "Do not guess a channel name or a date; use it only after a search gave you both.",
    ),
    "list_prs": (
        "List the pull requests of this product. Optional filters: status (open, merged, closed_unmerged), "
        "author login (substring) and a topic text. Returns link, status, date, author, title and a summary "
        "snippet, 15 per page.",
        "Do not use it for questions that are not about pull requests.",
    ),
    "get_pr": (
        "Get the full details of one pull request (title, summary, status, author, reviews) by its link or number.",
        "Use it only for a pull request you already found with list_prs.",
    ),
    "list_records": (
        "List the documents (market research report, product vision, requirements, technical specifications, "
        "system design), the meeting transcripts, or the shared URLs of this product. kind is documents, meetings "
        "or urls. Returns id, type, date and author (or participants), 15 per page.",
        "Do not use it for questions about Slack conversations or pull requests.",
    ),
    "get_record": (
        "Read one document, meeting transcript or URL record by its id (from list_records). Long texts are paged "
        "with offset.",
        "Use it only with an id that a listing returned.",
    ),
    "submit_answer": (
        "Submit the final answer to the question. values: the answer items (employee IDs, pull request links or "
        "URLs). evidence_ids: ids of the records that support the answer. If the records cannot answer the "
        "question, set answerable to false and leave values empty. Call it once, when you are done.",
        "",
    ),
    # ---- 수정 1차: 집계 도구 (EXTRA_TOOLS=count_by 일 때만 서버에 추가) ----
    "count_by": (
        "Count records and group the counts. source is slack (messages) or prs (pull requests). group_by is "
        "author, channel or date for slack, and author or status for prs. query (optional): only records that "
        "contain ALL of these words are counted. status (optional, prs only): open, merged or closed_unmerged. "
        "Returns the total and the top 10 groups. It counts word matches, it does not understand meaning.",
        "",
    ),
    # ---- 세트 A에만 있는 겹치는 도구 ----
    "search_all": (
        "Search everything of this product (Slack messages, pull requests, documents, meetings, URLs) by "
        "keywords and return the best matches.",
        "",
    ),
    "find_messages": (
        "Find Slack messages that match the given text. Returns the matching messages.",
        "",
    ),
    "get_thread": (
        "Get the conversation of a Slack channel on a given date.",
        "",
    ),
    "find_pr_by_topic": (
        "Find pull requests about a topic. Returns the matching pull requests.",
        "",
    ),
}
SET_B = ["search_slack", "read_slack_day", "list_prs", "get_pr", "list_records", "get_record", "submit_answer"]
SET_A = SET_B + ["search_all", "find_messages", "get_thread", "find_pr_by_topic"]
DATA_TOOLS_EXCLUDED = {"submit_answer"}  # "도구 호출 수"를 셀 때 빼는 도구


def clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated: showing {max_chars} of {len(text)} characters]"


def _page(rows: list[str], page: int, total_label: str) -> str:
    pages = max(1, -(-len(rows) // PAGE))
    page = max(1, min(page, pages))
    chunk = rows[(page - 1) * PAGE: page * PAGE]
    head = f"{total_label}: {len(rows)} found, page {page} of {pages}"
    return head + ("\n" + "\n".join(chunk) if chunk else "\nNo results.")


def _msg_line(m: dict, snippet: int | None = None) -> str:
    text = " ".join(m["text"].split())
    if snippet and len(text) > snippet:
        text = text[:snippet] + "..."
    return f"[{m['id']}] {m['channel']} | {m['date']} {m['time'][11:16]} | {m['author']}: {text}"


def _pr_line(c: Corpus, p: dict) -> str:
    summary = " ".join(str(p.get("summary", "")).split())[:110]
    return (f"{p.get('link')} | {c.pr_status(p)} | {str(p.get('created_at', ''))[:10]} | "
            f"{p.get('user', {}).get('login', '')} | {p.get('title', '')} | {summary}")


def _record_line(r: dict) -> str:
    if r["kind"] == "urls":
        return f"{r['id']} | {r['link']} | {' '.join(r['text'].split())[:100]}"
    if r["kind"] == "meetings":
        return f"{r['id']} | {r['type']} | {r['date']} | participants: {', '.join(r['participants'])}"
    return f"{r['id']} | {r['type']} | {r['date']} | author: {r['author']}"


def make_tools(c: Corpus, toolset: str = "B", variant: str = "basic", max_chars: int = 4000,
               extras: tuple[str, ...] = ()):
    """(이름, 함수, 설명) 목록을 만든다. 함수의 타입 힌트가 입력값 규격이 된다."""
    answers: list[dict] = []  # submit_answer로 받은 답 (시험과 실행기가 읽는다)

    def search_slack(query: str, channel: str | None = None, date: str | None = None) -> str:
        hits, total = c.search_slack(query, channel, date)
        if not hits:
            return "No matching Slack messages."
        return clip(f"{total} matches, showing {len(hits)}:\n" + "\n".join(_msg_line(m, 160) for m in hits), max_chars)

    def read_slack_day(channel: str, date: str) -> str:
        day = c.slack_day(channel, date)
        if not day:
            return f"No messages in channel '{channel}' on {date}. Check the channel name and the date."
        return clip(f"{channel} on {date}: {len(day)} messages\n" + "\n".join(_msg_line(m) for m in day), max_chars)

    def list_prs(status: Status | None = None, author: str | None = None, text: str | None = None,
                 page: int = 1) -> str:
        rows = [_pr_line(c, p) for p in c.list_prs(status, author, text)]
        return clip(_page(rows, page, "Pull requests"), max_chars)

    def get_pr(pr: str) -> str:
        p = c.get_pr(pr)
        if p is None:
            return f"No pull request found for '{pr}'."
        reviews = "; ".join(f"{r.get('user', {}).get('login', '')}: {r.get('state', '')} {r.get('comment', '')}"
                            for r in p.get("reviews", [])) or "none"
        return clip(f"link: {p.get('link')}\nstatus: {c.pr_status(p)}\ncreated: {p.get('created_at')}\n"
                    f"author: {p.get('user', {}).get('login', '')}\ntitle: {p.get('title')}\n"
                    f"summary: {p.get('summary')}\nreviews: {reviews}", max_chars)

    def list_records(kind: Kind, page: int = 1) -> str:
        rows = [_record_line(r) for r in c.list_records(kind)]
        return clip(_page(rows, page, f"Records ({kind})"), max_chars)

    def get_record(record_id: str, offset: int = 0) -> str:
        r = c.get_record(record_id)
        if r is None:
            return f"No record with id '{record_id}'."
        meta = _record_line(r)
        body = r["text"]
        part = body[offset: offset + max_chars]
        more = f"\n... [showing characters {offset}-{offset + len(part)} of {len(body)}; use offset={offset + len(part)} for more]" \
            if offset + len(part) < len(body) else ""
        return f"{meta}\n{part}{more}"

    def submit_answer(values: list[str], evidence_ids: list[str] | None = None, answerable: bool = True) -> str:
        answers.append({"values": list(values), "evidence_ids": list(evidence_ids or []), "answerable": answerable})
        return "Answer recorded."

    def count_by(source: Literal["slack", "prs"], group_by: str, query: str | None = None,
                 status: Status | None = None) -> str:
        if source == "slack":
            if group_by not in ("author", "channel", "date"):
                return "For slack, group_by must be author, channel or date."
            groups, total = c.count_slack(query, group_by)
        else:
            if group_by not in ("author", "status"):
                return "For prs, group_by must be author or status."
            groups, total = c.count_prs(query, status, group_by)
        top = "\n".join(f"{k}: {n}" for k, n in groups[:10]) or "No matches."
        return clip(f"{total} records matched, {len(groups)} groups. Top 10:\n{top}", max_chars)

    # ---- 세트 A에만 있는, 기능이 겹치는 도구 ----
    def search_all(query: str) -> str:
        parts = [f"Slack: " + " || ".join(_msg_line(m, 120) for m in c.search_slack(query)[0][:5])]
        parts.append("PRs: " + " || ".join(_pr_line(c, p) for p in c.search_prs(query, 3)))
        parts.append("Records: " + " || ".join(_record_line(r) for r in c.search_records(query, 3)))
        return clip("\n".join(parts), max_chars)

    def find_messages(text: str) -> str:
        return search_slack(text)

    def get_thread(channel: str, date: str) -> str:
        return read_slack_day(channel, date)

    def find_pr_by_topic(topic: str) -> str:
        return list_prs(None, None, topic)

    funcs: dict[str, Callable] = {
        "search_slack": search_slack, "read_slack_day": read_slack_day, "list_prs": list_prs, "get_pr": get_pr,
        "list_records": list_records, "get_record": get_record, "submit_answer": submit_answer,
        "search_all": search_all, "find_messages": find_messages, "get_thread": get_thread,
        "find_pr_by_topic": find_pr_by_topic, "count_by": count_by,
    }
    names = (SET_A if toolset.upper() == "A" else SET_B) + [e for e in extras if e in funcs]
    tools = []
    for name in names:
        basic, avoid = DESCRIPTIONS[name]
        # "쓰지 않는 경우" 문장은 세트 B에서 variant=avoid일 때만 붙인다 (설계서의 C3)
        description = f"{basic} {avoid}".strip() if (variant == "avoid" and toolset.upper() == "B") else basic
        tools.append((name, funcs[name], description))
    return tools, answers
