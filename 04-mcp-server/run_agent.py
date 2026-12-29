"""04 실행기: 질문마다 MCP 서버를 stdio로 띄워 연결하고, 모델이 도구를 부르는 루프를 돌린다.

조건 (DESIGN.md)
  C1 = 세트 A(겹침 11개) + 기본 설명      C2 = 세트 B(독립 7개) + 기본 설명      C3 = 세트 B + "쓰지 않는 경우" 설명
모델은 질문 문장만 본다 (질문 id, 유형, 정답은 보이지 않는다).

예
  python run_agent.py --condition C2 --dry-run            # 비용 사전 추정만 (API 호출 없음)
  python run_agent.py --condition C2 --limit 3            # 소량 시험 (유료, 몇 센트)
  python run_agent.py --condition C2                      # 92문항 전체 (유료)
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
import workflows
CONDITIONS = {"C1": ("A", "basic"), "C2": ("B", "basic"), "C3": ("B", "avoid")}
PRICE = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00), "gpt-4o-mini": (0.15, 0.60)}  # $/1M 토큰 (입력, 출력)
SYSTEM_PROMPT = (
    "You answer questions about one software product using tools that read its company records "
    "(Slack messages, pull requests, documents, meeting transcripts, shared URLs).\n"
    "- If a question can be answered without those records, answer it directly in plain text and call no tool.\n"
    "- Otherwise use the tools to find the answer, then call submit_answer exactly once with the final answer: "
    "values are employee IDs (eid_...), pull request links or URLs, as the question asks.\n"
    "- If the records do not contain the answer, call submit_answer with answerable=false and empty values."
)


# 수정 1차 (DESIGN.md "수정 1차"): 프롬프트에 붙이는 지침. 1 = 조건 확인, 2 = PR 선택. 3 = count_by 도구(서버 쪽).
FIX_RULES = {
    "1": (
        "- Before answering, check every specific condition in the question (a company name, a person's role, a status, a "
        "reason). A company name counts only if it appears in the records you read. A role counts only if a record "
        "states it; a person commenting on a document does not make them hold a role. If a condition cannot be found "
        "after about 3 targeted searches, stop searching and call submit_answer with answerable=false."
    ),
    "2": (
        "- For questions about pull requests: first filter list_prs by the status the question implies (PRs that "
        "\"need to be merged\" or \"need to be closed\" are still open), then compare the titles and summaries of ALL "
        "candidates with the topic and submit every PR that matches, not only the first similar one. A question about "
        "PRs that were \"reverted\" asks for the original PR that was later reverted, not for the Revert PR itself."
    ),
}


def system_prompt(fixes: str) -> str:
    return SYSTEM_PROMPT + "".join("\n" + FIX_RULES[f] for f in fixes if f in FIX_RULES)


def to_openai_tools(mcp_tools) -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                              "parameters": t.input_schema}} for t in mcp_tools]


def result_text(res) -> str:
    text = "\n".join(getattr(c, "text", "") for c in res.content)
    return ("[tool error] " + text) if res.is_error else text


async def run_routed(route, q, session, client, model, row, args) -> None:
    """수정 2차 경로: 코드가 절차를 쥐고 MCP 도구로 조회하고, 모델은 조건 뽑기/점수/고르기만 한다."""
    async def call_tool(name, arguments):
        res = await session.call_tool(name, arguments)
        out = result_text(res)
        row["calls"].append({"name": name, "args": arguments, "result_chars": len(out), "error": res.is_error})
        return out

    async def llm(system, user):
        kwargs = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                  "temperature": 0}
        if args.reasoning_effort != "default":
            kwargs["reasoning_effort"] = args.reasoning_effort
        resp = await asyncio.to_thread(lambda: client.chat.completions.create(**kwargs))
        if resp.usage:
            row["usage"]["in"] += resp.usage.prompt_tokens
            row["usage"]["out"] += resp.usage.completion_tokens
        row["steps"] += 1
        return resp.choices[0].message.content or ""

    out = await workflows.run_route(route, q["question"], call_tool, llm)
    row["route_info"] = out["info"]
    row["submit"] = {"values": out["values"], "evidence_ids": [], "answerable": out["answerable"]}
    row["calls"].append({"name": "submit_answer", "args": row["submit"], "result_chars": 0, "error": False})


async def run_question(client, model: str, q: dict, condition: str, args) -> dict:
    """한 질문을 끝까지 돌리고 기록 한 줄을 돌려준다."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    toolset, variant = CONDITIONS[condition]
    route = workflows.classify(q["question"]) if args.route else None
    env = {**os.environ, "PRODUCT": q["product"], "TOOLSET": toolset, "DESC_VARIANT": variant,
           "TOOL_MAX_CHARS": str(20000 if route else args.max_chars), "PYTHONIOENCODING": "utf-8",
           "EXTRA_TOOLS": "count_by" if "3" in args.fixes else ""}
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "server.py")], env=env, cwd=str(HERE))
    row = {"id": q["id"], "type": q["type"], "product": q["product"],
           "condition": condition + (f"+F{args.fixes}" if args.fixes else "") + ("+R" if args.route else ""),
           "route": route, "model": model,
           "calls": [], "submit": None, "final_text": "", "steps": 0, "usage": {"in": 0, "out": 0},
           "hit_step_limit": False, "error": None}
    messages = [{"role": "system", "content": system_prompt(args.fixes)}, {"role": "user", "content": q["question"]}]
    try:
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                if route:
                    await run_routed(route, q, session, client, model, row, args)
                    return row
                tools = to_openai_tools((await session.list_tools()).tools)
                for step in range(args.max_steps):
                    row["steps"] = step + 1
                    kwargs = {"model": model, "messages": messages, "tools": tools, "temperature": 0}
                    if args.reasoning_effort != "default":
                        kwargs["reasoning_effort"] = args.reasoning_effort
                    resp = await asyncio.to_thread(lambda: client.chat.completions.create(**kwargs))
                    if resp.usage:
                        row["usage"]["in"] += resp.usage.prompt_tokens
                        row["usage"]["out"] += resp.usage.completion_tokens
                    msg = resp.choices[0].message
                    calls = msg.tool_calls or []
                    if not calls:
                        row["final_text"] = msg.content or ""
                        break
                    messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
                    for c in calls:
                        name, raw = c.function.name, c.function.arguments
                        try:
                            arguments = json.loads(raw or "{}")
                        except json.JSONDecodeError:
                            arguments = None
                        entry = {"name": name, "args": arguments if arguments is not None else raw}
                        if arguments is None:
                            out = "[tool error] arguments are not valid JSON"
                        else:
                            res = await session.call_tool(name, arguments)
                            out = result_text(res)
                            if name == "submit_answer" and not res.is_error:
                                row["submit"] = arguments
                        entry["result_chars"] = len(out)
                        entry["error"] = out.startswith("[tool error]")
                        row["calls"].append(entry)
                        messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
                    if row["submit"] is not None:
                        break  # 답을 냈으면 끝낸다
                else:
                    row["hit_step_limit"] = True
    except Exception as e:  # 한 질문의 실패가 전체를 멈추지 않게 한다
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    return row


def load_questions(args) -> list[dict]:
    path = HERE / "data" / "questions.jsonl"
    if not path.exists():
        raise SystemExit("data/questions.jsonl이 없습니다. 먼저 python build_questions.py")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.types:
        rows = [r for r in rows if r["type"] in args.types.split(",")]
    if args.limit:  # 유형이 골고루 섞이도록 유형별로 번갈아 뽑는다
        by_type: dict[str, list] = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)
        picked, i = [], 0
        while len(picked) < args.limit and any(by_type.values()):
            for t in list(by_type):
                if by_type[t] and len(picked) < args.limit:
                    picked.append(by_type[t].pop(0))
            i += 1
        rows = picked
    return rows


def cost_of(usage: dict, model: str) -> float | None:
    if model not in PRICE:
        return None
    p_in, p_out = PRICE[model]
    return (usage["in"] * p_in + usage["out"] * p_out) / 1e6


async def estimate(args, questions: list[dict]) -> None:
    """API를 부르지 않고 비용을 어림한다: 실제 서버의 도구 목록 크기를 재고, 호출 횟수는 가정한다."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    toolset, variant = CONDITIONS[args.condition]
    env = {**os.environ, "PRODUCT": "SearchFlow", "TOOLSET": toolset, "DESC_VARIANT": variant,
           "TOOL_MAX_CHARS": str(args.max_chars), "PYTHONIOENCODING": "utf-8"}
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "server.py")], env=env, cwd=str(HERE))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = to_openai_tools((await session.list_tools()).tools)
    per_char = 1 / 3.5  # 토큰 수 ≈ 글자 수 / 3.5 (영어 기준 어림)
    base = (len(json.dumps(tools)) + len(SYSTEM_PROMPT)) * per_char + 30
    result_tokens = args.max_chars * per_char * 0.8  # 도구 결과는 보통 최대 글자 수보다 조금 짧다
    n_general = sum(q["type"] == "general" for q in questions)
    n_task = len(questions) - n_general
    print(f"조건 {args.condition}: 도구 {len(tools)}개, 도구 정의+시스템 프롬프트 약 {base:.0f} 토큰")
    p_in, p_out = PRICE.get(args.model, (None, None))
    for label, calls in (("적게(조회 2번 + 제출)", 3), ("보통(조회 4번 + 제출)", 5), ("많게(조회 7번 + 제출)", 8)):
        tin = n_general * base + n_task * sum(base + k * (result_tokens + 60) for k in range(calls))
        tout = n_general * 60 + n_task * calls * 60
        cost = f"${(tin * p_in + tout * p_out) / 1e6:.3f}" if p_in else "?"
        print(f"  {label}: 입력 {tin / 1e6:.2f}M + 출력 {tout / 1e6:.3f}M 토큰 -> {cost}  ({args.model})")
    print("  (어림값입니다. 소량 시험 결과로 보정합니다. 추론 토큰은 reasoning_effort=none이면 거의 0이라고 가정)")


async def main_async(args) -> None:
    questions = load_questions(args)
    if args.dry_run:
        await estimate(args, questions)
        return
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(HERE.parent / ".env")
    client = OpenAI()
    tag = args.condition + (f"F{args.fixes}" if args.fixes else "") + ("R" if args.route else "")
    out = Path(args.out) if args.out else HERE / "results" / f"{tag}_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    elif out.exists():
        raise SystemExit(f"{out}가 이미 있습니다. 이어서 하려면 --resume, 새로 하려면 파일을 옮기세요.")
    todo = [q for q in questions if q["id"] not in done]
    print(f"{tag} {args.model}: {len(todo)}문항 실행 (이미 한 {len(done)}문항 건너뜀)")
    sem, lock = asyncio.Semaphore(args.workers), asyncio.Lock()
    total = {"in": 0, "out": 0}

    async def one(q):
        async with sem:
            row = await run_question(client, args.model, q, args.condition, args)
        async with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            total["in"] += row["usage"]["in"]
            total["out"] += row["usage"]["out"]
            c = cost_of(total, args.model)
            print(f"  {q['type']:<12} calls={len(row['calls'])} err={row['error'] is not None}"
                  f"  누적 ${c:.3f}" if c is not None else f"  {q['type']}", flush=True)
            if args.budget and c is not None and c > args.budget:
                print(f"예산 ${args.budget} 초과로 멈춥니다.")
                os._exit(2)

    await asyncio.gather(*(one(q) for q in todo))
    print(f"끝. 입력 {total['in']:,} + 출력 {total['out']:,} 토큰 -> ${cost_of(total, args.model) or 0:.3f}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--reasoning-effort", default="none", help="none|low|...|default(보내지 않음)")
    p.add_argument("--fixes", default="", help="수정 1차: 1=조건 확인 지침, 2=PR 선택 지침, 3=count_by 도구 (예: 12)")
    p.add_argument("--route", action="store_true", help="수정 2차: PR/사람 질문은 코드가 절차를 쥐는 경로로 (workflows.py)")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--max-chars", type=int, default=3000, help="도구 결과 최대 글자 수")
    p.add_argument("--limit", type=int, help="유형이 섞이게 앞에서 N문항만")
    p.add_argument("--types", help="예: pr,general")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget", type=float, help="누적 비용(달러)이 넘으면 멈춘다")
    p.add_argument("--out")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
