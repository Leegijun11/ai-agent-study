"""03 도구 선택 평가: 검색으로 뽑은 후보 목록에서 LLM이 고르는지 (E의 검색 버전).

tool_search.py가 저장한 순위(results/search_<방법>.json)에서 상위 k개를 후보로 LLM에게 한 번 묻고,
run_eval_e.py와 같은 규칙으로 채점한다: correct = 호출이 1개 이상이고 부른 도구가 전부 정답 도구 목록 안.
E와 다른 점: 정답이 후보에 없을 수 있고(검색이 놓침), 방해 도구가 질문과 비슷한 것들이며, 후보는 검색 순위대로 준다.

보조로 처음부터 기록하는 것(E에서 약점으로 드러난 것): 정답이 후보에 있는가(in_list), 정답 도구를 찾아낸 수,
정답 밖 도구를 부른 문제, 중복 호출, 호출 없음.

사용 예 (03-tool-selection-eval 폴더에서)
  python run_eval_s.py --dry-run
  python run_eval_s.py --methods bm25 emb --ks 10 20 50 --name s_baseline
"""
import argparse
import json
import os
import sys
from pathlib import Path

from run_eval_e import ask, judge, load_pool, load_tasks, to_openai_tools, PRICE

HERE = Path(__file__).parent


def load_rankings(method: str) -> dict[str, list[str]]:
    return json.loads((HERE / "results" / f"search_{method}.json").read_text(encoding="utf-8"))


def candidates(rankings: dict[str, list[str]], task_id: str, k: int) -> list[str]:
    return rankings[task_id][:k]


def row_stats(called: list[str], gold: list[str], cand: list[str]) -> dict:
    g = set(gold)
    return {"in_list": any(n in g for n in cand), "gold_in_list": sum(n in g for n in cand),
            "gold_called": len({c for c in called if c in g}), "off_gold": sum(c not in g for c in called),
            "dup": len(called) - len(set(called))}


def summarize(rows: list[dict], model: str) -> None:
    keys = sorted({(r["method"], r["k"]) for r in rows})
    head = f"{'방법':>5s} {'k':>3s} {'채점':>4s} {'정답':>4s} {'정답률':>6s} {'정답이후보에':>10s} {'후보에있을때':>10s} {'하나라도':>6s} {'찾은정답':>7s} {'정답밖호출문제':>12s} {'중복':>4s} {'호출없음':>6s} {'오류':>4s}"
    print("\n" + head)
    for m, k in keys:
        rs = [r for r in rows if r["method"] == m and r["k"] == k]
        sc = [r for r in rs if r["error"] is None]
        ok = sum(r["correct"] for r in sc)
        inl = [r for r in sc if r["in_list"]]
        ok_in = sum(r["correct"] for r in inl)
        found = sum(r["gold_called"] for r in sc)
        gold_total = sum(len(r["gold"]) for r in sc)
        print(f"{m:>5s} {k:3d} {len(sc):4d} {ok:4d} {ok / len(sc) * 100:5.1f}% {len(inl):10d} "
              f"{(ok_in / len(inl) * 100 if inl else 0):9.1f}% {sum(r['any_gold'] for r in sc):6d} "
              f"{found:3d}/{gold_total:<3d} {sum(1 for r in sc if r['off_gold']):12d} {sum(r['dup'] for r in sc):4d} "
              f"{sum(1 for r in sc if not r['called']):6d} {len(rs) - len(sc):4d}")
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
    ap.add_argument("--methods", nargs="+", default=["bm25", "emb"], choices=["bm25", "emb"])
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--name", default="s_run")
    ap.add_argument("--limit", type=int, help="앞에서 n문제만 (연결 확인용)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pool = load_pool(args.data)
    tasks = load_tasks(args.data, pool)
    if args.limit:
        tasks = tasks[: args.limit]
    ranks = {m: load_rankings(m) for m in args.methods}

    if args.dry_run:
        for m in args.methods:
            for k in args.ks:
                chars = [len(json.dumps(to_openai_tools(candidates(ranks[m], t["id"], k), pool), ensure_ascii=False)) for t in tasks]
                print(f"{m} k={k}: 문제당 도구 정의 평균 {sum(chars) / len(chars):,.0f}자, 입력 토큰 합계 약 {sum(chars) / 4:,.0f}개 (글자/4 추정)")
        print(f"\n총 호출 예정: {len(tasks)}문제 x {len(args.methods)}방법 x {len(args.ks)}크기 = {len(tasks) * len(args.methods) * len(args.ks)}번")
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
        for m in args.methods:
            for k in args.ks:
                for i, t in enumerate(tasks, 1):
                    cand = candidates(ranks[m], t["id"], k)
                    called, usage, error = ask(client, args.model, t, to_openai_tools(cand, pool))
                    correct, any_gold = judge(called, t["gold"])
                    row = {"id": t["id"], "category": t["category"], "method": m, "k": k, "model": args.model,
                           "gold": t["gold"], "called": called, "correct": bool(error is None and correct),
                           "any_gold": bool(error is None and any_gold), "usage": usage, "error": error,
                           **row_stats(called, t["gold"], cand)}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if i % 30 == 0:
                        print(f"  {m} k={k}: {i}/{len(tasks)}", flush=True)
    print(f"\n저장: {out_path}")
    summarize(rows, args.model)


if __name__ == "__main__":
    main()
