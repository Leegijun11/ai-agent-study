"""수정 2차: 질문 유형별로 코드가 절차를 쥐고, 데이터는 MCP 서버의 도구로 조회하는 경로.

모델이 하는 일은 "질문에서 조건 뽑기", "후보에 점수 매기기 / 기록 고르기"뿐이고,
후보 모으기, 상태 필터, 점수 기준 적용, eid 읽기, 제출은 코드가 한다. (DESIGN.md "수정 2차 계획")
"""
import json
import re

THRESHOLD, MAX_PICK = 8, 5

STATUS_PROMPT = (
    "Read the question about pull requests (PRs) and reply with JSON only: "
    '{"status": "open" | "merged" | "closed_unmerged" | "any", "reverted": true | false}.\n'
    "- PRs that \"need to be merged\", \"need to be closed\" or are \"not approved\" are still open: status open.\n"
    "- If the question asks for PRs that were reverted (reverted because of bugs, etc.), the answer is the original "
    "PR that was merged and later reverted: status merged and reverted true.\n"
    "- Otherwise use any."
)
SCORE_PROMPT = (
    "You get a question about pull requests and a numbered list of candidate PRs (title | summary). Rate how well "
    "each PR matches the TOPIC of the question from 0 (unrelated) to 10 (exactly that topic). Ignore status words "
    "such as merged, approved or closed; the candidates are already filtered. Reply with JSON only: "
    '{"scores": {"1": 7, "2": 0, ...}} with one score for every number.'
)
PICK_PROMPT = (
    "You get a question that asks for employee IDs and a list of records (documents and pull requests) with their "
    "authors. Pick the records whose AUTHORS are the people the question asks for. Rules: for a question about people "
    "with a role who worked on a release, pick the documents whose type matches that role (decide the match yourself "
    "from the type names) and, for the previous release, pick the earlier documents, not the newest ones. For a "
    "question about engineers who resolved an issue or shared demos, pick the pull requests whose topic matches. "
    'Reply with JSON only: {"picked": ["D1", "P3", ...]} using the keys shown. Pick none if nothing matches.'
)


ROLE_PROMPT = (
    "You get a question that asks for the employee IDs of people with a given role who worked on a release, and the list "
    "of document types in the company records. Reply with JSON only: {\"types\": [...]} listing the document type(s) "
    "from the list that a person with that role would author. Use the exact type names. If no type fits the role, "
    "return an empty list."
)


def classify(question: str) -> str | None:
    """질문 문장만 보고 경로를 정한다. 해당 없으면 None(자유 루프).
    PR 경로는 링크를 달라는 질문만 탄다(PR이라는 단어만으로 가면 "pull request가 뭐냐" 같은 일반 질문까지 걸린다)."""
    q = question.lower()
    has_eid = "employee id" in q
    if not has_eid and "link" in q and (re.search(r"\bprs?\b", q) or "pull request" in q):
        return "pr"
    if has_eid and any(k in q for k in ("previous release", "resolved issues", "shared demo")):
        return "person"
    return None


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


async def collect_pages(call_tool, name: str, args: dict) -> list[str]:
    """쪽 나누기가 있는 목록 도구를 끝까지 읽어 데이터 줄만 모은다."""
    lines, page = [], 1
    while page < 60:
        text = await call_tool(name, {**args, "page": page})
        head, *body = text.split("\n")
        lines += [b for b in body if b.strip() and not b.startswith("No results")]
        m = re.search(r"page (\d+) of (\d+)", head)
        if not m or int(m.group(1)) >= int(m.group(2)):
            break
        page += 1
    return lines


def parse_pr(line: str) -> dict:
    link, status, date, author, title, *rest = (line.split(" | ", 5) + [""] * 6)[:6]
    return {"link": link, "status": status, "author": author, "title": title, "summary": rest[0] if rest else ""}


async def pr_route(question: str, call_tool, llm) -> dict:
    cond = parse_json(await llm(STATUS_PROMPT, question))
    status = cond.get("status") if cond.get("status") in ("open", "merged", "closed_unmerged") else None
    args = {"status": status} if status else {}
    prs = [parse_pr(x) for x in await collect_pages(call_tool, "list_prs", args)]
    if cond.get("reverted"):
        prs = [p for p in prs if not p["title"].lower().startswith("revert")]
    info = {"status": status, "reverted": bool(cond.get("reverted")), "candidates": len(prs)}
    if not prs:
        return {"values": [], "answerable": False, "info": info}
    listing = "\n".join(f"{i} | {p['title']} | {p['summary']}" for i, p in enumerate(prs, 1))
    out = parse_json(await llm(SCORE_PROMPT, f"Question: {question}\n\nCandidates:\n{listing}"))
    scores = out.get("scores", {})
    if isinstance(scores, list):
        scores = {str(i): s for i, s in enumerate(scores, 1)}
    ranked = sorted(((float(s), int(k)) for k, s in scores.items() if str(k).isdigit() and 1 <= int(k) <= len(prs)
                     and isinstance(s, (int, float))), key=lambda t: (-t[0], t[1]))
    picked = [prs[k - 1]["link"] for s, k in ranked if s >= THRESHOLD][:MAX_PICK]
    info["scored"] = len(ranked)
    info["scores"] = {prs[k - 1]["link"]: s for s, k in ranked}  # 기준을 바꿔 다시 계산하려고 저장
    return {"values": picked, "answerable": bool(picked), "info": info}


async def role_route(question: str, docs: list[str], llm) -> dict:
    """역할 질문: 모델은 문서 유형만 고르고, 코드가 현재 릴리스(유형별 가장 최근 문서)를 빼고 작성자를 모은다."""
    rows = []
    for d in docs:
        rid, rtype, date, author = (d.split(" | ") + [""] * 4)[:4]
        rows.append({"id": rid, "type": rtype, "date": date, "author": author.replace("author:", "").strip()})
    types = sorted({r["type"] for r in rows})
    out = parse_json(await llm(ROLE_PROMPT, f"Question: {question}\n\nDocument types: " + ", ".join(types)))
    chosen = [t for t in out.get("types", []) if t in types]
    newest = {t: max(r["date"] for r in rows if r["type"] == t) for t in types}
    used = [r for r in rows if r["type"] in chosen and r["date"] != newest[r["type"]]]
    eids = []
    for r in used:
        if r["author"].startswith("eid_") and r["author"] not in eids:
            eids.append(r["author"])
    return {"values": eids, "answerable": bool(eids), "info": {"types": chosen, "docs": [r["id"] for r in used]}}


async def person_route(question: str, call_tool, llm) -> dict:
    docs = await collect_pages(call_tool, "list_records", {"kind": "documents"})
    if "previous release" in question.lower():
        return await role_route(question, docs, llm)
    prs = [parse_pr(x) for x in await collect_pages(call_tool, "list_prs", {})]
    recs, lines = {}, []
    for i, d in enumerate(docs, 1):
        rid, rtype, date, author = (d.split(" | ") + [""] * 4)[:4]
        key = f"D{i}"
        recs[key] = author.replace("author:", "").strip()
        lines.append(f"{key} | document | {rtype} | {date[:10]} | author {recs[key]} | {rid}")
    for i, p in enumerate(prs, 1):
        key = f"P{i}"
        recs[key] = p["author"]
        lines.append(f"{key} | PR | {p['title']} | author {p['author']} | {p['summary'][:80]}")
    out = parse_json(await llm(PICK_PROMPT, f"Question: {question}\n\nRecords:\n" + "\n".join(lines)))
    picked = [k for k in out.get("picked", []) if k in recs]
    eids = []
    for k in picked:
        if recs[k].startswith("eid_") and recs[k] not in eids:
            eids.append(recs[k])
    return {"values": eids, "answerable": bool(eids), "info": {"picked": picked, "records": len(recs)}}


async def run_route(route: str, question: str, call_tool, llm) -> dict:
    return await (pr_route if route == "pr" else person_route)(question, call_tool, llm)
