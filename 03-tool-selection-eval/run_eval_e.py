"""03 도구 선택 평가: 최종용 E (LiveMCPBench) 실행기.

하는 일: 문제마다 정답 도구 + 무작위 방해 도구로 후보 목록(20개 또는 50개)을 만든다
-> LLM에게 한 번 묻는다(도구는 실행하지 않는다) -> 부른 도구 이름을 정답 도구와 비교한다.

채점 규칙(돌리기 전에 정해 둔 것):
  correct = 호출이 1개 이상이고, 부른 도구 이름이 전부 정답 도구 목록 안에 있다.
  (보조 기록) any_gold = 부른 도구 중 하나라도 정답 목록 안에 있다. 입력값은 보지 않는다.

후보 목록 규칙:
  - 정답 도구는 항상 넣는다. 나머지는 풀의 다른 도구에서 문제 id와 seed로 고정된 무작위로 뽑는다.
  - 방해 도구는 문제마다 한 번 섞어 두고 앞에서 k개를 쓴다. 그래서 50개 목록은 20개 목록을 포함한다.
  - 목록 안의 순서도 문제 id와 seed로 고정해서 섞는다(정답이 늘 앞에 오지 않게).
  - 풀은 이름 기준이다. 이름이 겹치는 도구(17건)는 나중 것이 남는다.

사용 예 (03-tool-selection-eval 폴더에서)
  python run_eval_e.py --dry-run
  python run_eval_e.py --sizes 20 50 --name e_baseline
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-6-luna": (0.10, 0.50), "gpt-5.6-luna": (0.20, 1.20),
         "gpt-6.1-terra": (1.00, 5.00), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00)}
API_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")  # OpenAI가 허용하는 도구 이름 (풀의 508개는 전부 통과함)


def load_pool(root: Path) -> dict[str, dict]:
    """이름 -> 도구 정의 {name, description, inputSchema}."""
    servers = json.loads((root / "livemcpbench" / "tools.json").read_text(encoding="utf-8"))
    pool = {}
    for server in servers:
        for block in server["tools"].values():
            for tool in block.get("tools", []):
                pool[tool["name"]] = tool
    return pool


def gold_names(task: dict) -> list[str]:
    names = []
    for line in task["Annotator Metadata"].get("Tools", "").split("\n"):
        match = re.match(r"\s*\d+\.\s*(.+)", line)
        if match:
            names.append(match.group(1).strip())
    return names


def load_tasks(root: Path, pool: dict[str, dict]) -> list[dict]:
    """정답 도구가 있고 전부 풀에서 찾아지는 문제만 (README의 90개)."""
    annotations = json.loads((root / "livemcpbench" / "all_annotations.json").read_text(encoding="utf-8"))
    tasks = []
    for a in annotations:
        gold = gold_names(a)
        if gold and all(g in pool for g in gold):
            tasks.append({"id": a["task_id"], "category": a["category"], "question": a["Question"],
                          "gold": list(dict.fromkeys(gold))})
    return tasks


def build_candidates(task: dict, pool: dict[str, dict], size: int, seed: int) -> list[str]:
    """정답 + 방해 도구로 size개짜리 이름 목록. 같은 task/seed면 항상 같은 결과."""
    gold = task["gold"]
    others = sorted(n for n in pool if n not in set(gold))
    rng = random.Random(f"{seed}-{task['id']}-distractors")
    rng.shuffle(others)
    names = gold + others[: max(0, size - len(gold))]
    random.Random(f"{seed}-{task['id']}-{size}-order").shuffle(names)
    return names


def fix_draft4(node):
    """옛 JSON Schema(draft-4)의 `exclusiveMinimum: true, minimum: 0`를 새 형식(`exclusiveMinimum: 0`)으로 바꾼다.

    풀의 read_pdf 도구가 이 옛 형식이라 OpenAI API가 400 오류로 거절했다(첫 실행에서 21번).
    도구의 뜻은 바꾸지 않고 형식만 맞추는 것이다. exclusiveMaximum도 같은 방식으로 처리한다.
    """
    if isinstance(node, list):
        return [fix_draft4(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: fix_draft4(v) for k, v in node.items()}
    for excl, bound in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
        if isinstance(out.get(excl), bool):
            flag = out.pop(excl)
            if flag and bound in out:
                out[excl] = out.pop(bound)
    return out


def to_openai_tools(names: list[str], pool: dict[str, dict]) -> list[dict]:
    tools = []
    for n in names:
        t = pool[n]
        tools.append({"type": "function", "function": {
            "name": n, "description": (t.get("description") or "").strip(),
            "parameters": fix_draft4(t.get("inputSchema") or {"type": "object", "properties": {}})}})
    return tools


def judge(called: list[str], gold: list[str]) -> tuple[bool, bool]:
    """(correct, any_gold)"""
    g = set(gold)
    return bool(called) and all(c in g for c in called), any(c in g for c in called)


def ask(client, model: str, task: dict, tools: list[dict]):
    try:
        resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": task["question"]}],
                                              tools=tools, temperature=0)
    except Exception as e:
        return [], {}, f"{type(e).__name__}: {e}"[:300]
    usage = {"in": resp.usage.prompt_tokens, "out": resp.usage.completion_tokens} if resp.usage else {}
    called = [c.function.name for c in (resp.choices[0].message.tool_calls or [])]
    return called, usage, None


def summarize(rows: list[dict], model: str) -> None:
    sizes = sorted({r["size"] for r in rows})
    print(f"\n{'후보 수':>6s} {'채점':>5s} {'정답':>5s} {'정답률':>7s} {'하나라도':>8s} {'호출없음':>8s} {'오류':>5s}")
    for s in sizes:
        rs = [r for r in rows if r["size"] == s]
        scored = [r for r in rs if r["error"] is None]
        ok = sum(r["correct"] for r in scored)
        anyg = sum(r["any_gold"] for r in scored)
        nocall = sum(1 for r in scored if not r["called"])
        print(f"{s:6d} {len(scored):5d} {ok:5d} {ok / len(scored) * 100 if scored else 0:6.1f}% {anyg:8d} {nocall:8d} {len(rs) - len(scored):5d}")
    tin = sum(r["usage"].get("in", 0) for r in rows)
    tout = sum(r["usage"].get("out", 0) for r in rows)
    line = f"토큰: 입력 {tin:,} / 출력 {tout:,}"
    if model in PRICE:
        p_in, p_out = PRICE[model]
        line += f" -> 약 ${(tin * p_in + tout * p_out) / 1e6:.4f}"
    print(line)


def main(client=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50], help="후보 목록 크기")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--name", default="e_run", help="결과 파일 이름 (results/<name>.jsonl)")
    ap.add_argument("--limit", type=int, help="앞에서 n문제만 (연결 확인용)")
    ap.add_argument("--dry-run", action="store_true", help="API를 부르지 않고 구성과 토큰 추정만 출력")
    args = ap.parse_args()

    pool = load_pool(args.data)
    tasks = load_tasks(args.data, pool)
    if args.limit:
        tasks = tasks[: args.limit]
    bad = [n for n in pool if not API_NAME.fullmatch(n)]
    print(f"풀 {len(pool)}개 도구, 채점 가능 문제 {len(tasks)}개, 이름 규칙 위반 {len(bad)}개")

    if args.dry_run:
        for size in args.sizes:
            chars = [len(json.dumps(to_openai_tools(build_candidates(t, pool, size, args.seed), pool), ensure_ascii=False)) for t in tasks]
            print(f"후보 {size}개: 문제당 도구 정의 평균 {sum(chars) / len(chars):,.0f}자 (최대 {max(chars):,}자), "
                  f"대략 입력 토큰 {sum(chars) / 4:,.0f}개 (글자/4 추정)")
        t = tasks[0]
        print("\n[첫 문제]", t["id"], t["category"], "\n질문:", t["question"][:200], "\n정답 도구:", t["gold"])
        print("후보 20개:", build_candidates(t, pool, 20, args.seed))
        print(f"\n총 호출 예정: {len(tasks)}문제 x {len(args.sizes)}크기 = {len(tasks) * len(args.sizes)}번")
        return

    if client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(HERE.parent / ".env")
        client = OpenAI()

    out_path = HERE / "results" / f"{args.name}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as f:
        for size in args.sizes:
            for i, task in enumerate(tasks, 1):
                names = build_candidates(task, pool, size, args.seed)
                called, usage, error = ask(client, args.model, task, to_openai_tools(names, pool))
                correct, any_gold = judge(called, task["gold"])
                row = {"id": task["id"], "category": task["category"], "size": size, "model": args.model,
                       "gold": task["gold"], "called": called, "correct": bool(error is None and correct),
                       "any_gold": bool(error is None and any_gold), "usage": usage, "error": error}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i % 30 == 0:
                    print(f"  후보 {size}개: {i}/{len(tasks)}", flush=True)
    print(f"\n저장: {out_path}")
    summarize(rows, args.model)


if __name__ == "__main__":
    main()
