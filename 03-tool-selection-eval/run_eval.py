"""03 도구 선택 평가: 하네스(실험 실행기).

하는 일: 범주별로 문제를 뽑는다 -> LLM에게 한 번 묻는다 -> 응답을 grader.py로 채점한다
-> 결과를 results/ 에 저장하고 범주별 정답률을 출력한다.

문제는 --seed와 범주 이름으로 고정해서 섞은 순서의 앞에서 n개를 가져온다.
그래서 같은 seed면 조건(모델, 설정)을 바꿔도 같은 문제를 쓰고, 문제 수를 줄인 시험(--smoke)은 본 실험의 부분집합이다.

사용 예 (03-tool-selection-eval 폴더에서)
  python run_eval.py --dry-run               # API 호출 없이 문제/도구 변환만 확인
  python run_eval.py --smoke                 # 범주마다 6문제 x 1회 (연결 확인)
  python run_eval.py --name dev_baseline --repeat 3
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

from grader import calls_from_message, grade, is_gradeable, to_api_name

HERE = Path(__file__).parent

# 개발용(dev) 범주별 문제 수. README의 설계: BFCL 합성 범주만 쓴다.
DEV_PLAN = {"simple": 30, "multiple": 50, "parallel": 40, "parallel_multiple": 40, "irrelevance": 40}
# 최종용 A(BFCL live) 범주별 문제 수. 작은 범주(live_parallel 16, live_parallel_multiple 24)는 전부 쓴다.
FINAL_A_PLAN = {"live_simple": 60, "live_multiple": 100, "live_parallel": 16, "live_parallel_multiple": 24, "live_irrelevance": 100}
SMOKE_N = 6
NO_ANSWER_FILE = {"irrelevance", "live_irrelevance"}  # 정답 파일이 없는 범주 (live_relevance는 정답 값이 없어 쓰지 않는다)
GOLD_EMPTY = {"irrelevance", "live_irrelevance"}  # 정답 = 아무 도구도 부르지 않기

# 100만 토큰당 달러 (제3자 집계 기준이라 달라졌을 수 있음)
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-6-luna": (0.10, 0.50), "gpt-5.6-luna": (0.20, 1.20), "gpt-6.1-terra": (1.00, 5.00),
         "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00)}

TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert_schema(node):
    """BFCL 입력값 정의를 JSON Schema로 바꾼다. dict->object, float->number, tuple->array, any->타입 생략."""
    if isinstance(node, list):
        return [convert_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            if value == "any":
                continue
            out[key] = TYPE_MAP.get(value, value)
        elif key in ("properties",) and isinstance(value, dict):
            # properties 안의 키는 입력값 이름이므로 이름을 그대로 두고 값만 변환한다
            out[key] = {name: convert_schema(spec) for name, spec in value.items()}
        else:
            out[key] = convert_schema(value) if isinstance(value, (dict, list)) else value
    return out


def to_openai_tools(functions: list[dict], hint: str = "") -> tuple[list[dict], dict[str, str]]:
    """BFCL 함수 목록 -> OpenAI tools, 그리고 API 이름 -> 원래 이름 표.

    hint: 있으면 모든 도구 설명 끝에 똑같이 덧붙인다(문제마다 다른 힌트를 주지 않는다).
    """
    tools, name_map = [], {}
    for fn in functions:
        api_name = to_api_name(fn["name"])
        name_map[api_name] = fn["name"]
        tools.append({"type": "function", "function": {
            "name": api_name,
            "description": (fn.get("description", "") + (" " + hint if hint else "")).strip(),
            "parameters": convert_schema(fn.get("parameters", {"type": "dict", "properties": {}})),
        }})
    return tools, name_map


def load_category(data_dir: Path, category: str) -> list[dict]:
    """범주의 문제와 정답을 합쳐 [{id, category, question, function, gold}]로 만든다. 채점 못 하는 문제는 뺀다."""
    root = data_dir / "bfcl"
    questions = read_jsonl(root / f"BFCL_v3_{category}.json")
    answers = {}
    if category not in NO_ANSWER_FILE:
        answers = {r["id"]: r["ground_truth"] for r in read_jsonl(root / "possible_answer" / f"BFCL_v3_{category}.json")}
    items = []
    for q in questions:
        if category in GOLD_EMPTY:
            gold = []
        else:
            gold = answers.get(q["id"])
            if gold is None or not is_gradeable(gold):
                continue
        items.append({"id": q["id"], "category": category, "question": q["question"],
                      "function": q["function"], "gold": gold})
    return items


def sample(items: list[dict], category: str, n: int, seed: int) -> list[dict]:
    order = sorted(items, key=lambda x: x["id"])
    random.Random(f"{seed}-{category}").shuffle(order)
    return order[:n]


def ask(client, model: str, item: dict, args) -> tuple[list[dict], dict, str | None]:
    """LLM에게 한 번 묻고 (호출 목록, 토큰 사용량, 오류 메시지)를 돌려준다."""
    tools, name_map = to_openai_tools(item["function"], args.description_hint)
    messages = item["question"][0]
    if args.system_prompt:  # 문제에 원래 system 메시지가 있어도 우리 지시를 맨 앞에 따로 둔다
        messages = [{"role": "system", "content": args.system_prompt}] + messages
    kwargs = dict(model=model, messages=messages, tools=tools, temperature=0)
    if args.reasoning_effort:
        kwargs["reasoning_effort"] = args.reasoning_effort
    if args.tool_choice:
        kwargs["tool_choice"] = args.tool_choice
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as e:  # API 오류는 틀린 답으로 세지 않고 따로 센다
        return [], {}, f"{type(e).__name__}: {e}"[:300]
    usage = {"in": resp.usage.prompt_tokens, "out": resp.usage.completion_tokens} if resp.usage else {}
    return calls_from_message(resp.choices[0].message, name_map), usage, None


def summarize(rows: list[dict], model: str) -> None:
    cats = sorted({r["category"] for r in rows})
    print(f"\n{'범주':22s} {'채점':>5s} {'정답':>5s} {'정답률':>7s} {'오류':>5s}")
    tot_n = tot_ok = tot_err = 0
    for cat in cats:
        scored = [r for r in rows if r["category"] == cat and r["error"] is None]
        errs = sum(1 for r in rows if r["category"] == cat and r["error"] is not None)
        ok = sum(r["correct"] for r in scored)
        rate = f"{ok / len(scored) * 100:.1f}%" if scored else "-"
        print(f"{cat:22s} {len(scored):5d} {ok:5d} {rate:>7s} {errs:5d}")
        tot_n, tot_ok, tot_err = tot_n + len(scored), tot_ok + ok, tot_err + errs
    if tot_n:
        print(f"{'전체(문제 수 가중)':22s} {tot_n:5d} {tot_ok:5d} {tot_ok / tot_n * 100:6.1f}% {tot_err:5d}")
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
    ap.add_argument("--plan", choices=["dev", "final_a"], default="dev", help="어느 문제 묶음을 쓸지 (dev: BFCL 합성, final_a: BFCL live)")
    ap.add_argument("--categories", nargs="+", help="범주 이름. 기본은 --plan의 범주 전부")
    ap.add_argument("--n", type=int, help="범주마다 문제 수. 기본은 DEV_PLAN 값(--smoke면 6)")
    ap.add_argument("--repeat", type=int, default=1, help="같은 문제를 몇 번 반복할지")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--tool-choice", choices=["auto", "required", "none"], help="기본은 지정하지 않음(API 기본값)")
    ap.add_argument("--description-hint", default="", help="모든 도구 설명 끝에 덧붙일 문장 (조건 실험용)")
    ap.add_argument("--system-prompt", default="", help="대화 맨 앞에 붙일 시스템 프롬프트 (조건 실험용)")
    ap.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high"], help="추론 모델용. 기본은 지정하지 않음")
    ap.add_argument("--name", default="run", help="결과 파일 이름 (results/<name>.jsonl)")
    ap.add_argument("--smoke", action="store_true", help="범주마다 6문제, 1회만")
    ap.add_argument("--dry-run", action="store_true", help="API를 부르지 않고 문제와 도구 변환만 확인")
    args = ap.parse_args()

    base_plan = FINAL_A_PLAN if args.plan == "final_a" else DEV_PLAN
    plan = {c: base_plan.get(c, 30) for c in (args.categories or base_plan)}
    if args.smoke:
        plan = {c: SMOKE_N for c in plan}
        args.repeat = 1
    elif args.n:
        plan = {c: args.n for c in plan}

    selected = []
    for cat, n in plan.items():
        items = load_category(args.data, cat)
        picked = sample(items, cat, n, args.seed)
        print(f"{cat}: 채점 가능 {len(items)}문제 중 {len(picked)}개 사용")
        selected += picked

    if args.dry_run:
        item = selected[0]
        tools, _ = to_openai_tools(item["function"])
        print("\n[첫 문제]", item["id"], "\n메시지:", json.dumps(item["question"][0], ensure_ascii=False)[:300])
        print("도구:", json.dumps(tools, ensure_ascii=False)[:600])
        print("정답:", json.dumps(item["gold"], ensure_ascii=False)[:300])
        print(f"\n총 호출 예정: {len(selected)}문제 x {args.repeat}회 = {len(selected) * args.repeat}번")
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
        for rep in range(args.repeat):
            for i, item in enumerate(selected, 1):
                calls, usage, error = ask(client, args.model, item, args)
                row = {"id": item["id"], "category": item["category"], "repeat": rep, "model": args.model,
                       "reasoning_effort": args.reasoning_effort, "hint": args.description_hint, "system": args.system_prompt, "calls": calls, "correct": bool(error is None and grade(calls, item["gold"])),
                       "usage": usage, "error": error}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  반복 {rep + 1}/{args.repeat}: {i}/{len(selected)}", flush=True)
    print(f"\n저장: {out_path}")
    summarize(rows, args.model)


if __name__ == "__main__":
    main()
