"""도구 검색 실험(run_eval_s.py)에서 틀린 문제를 직접 읽고 판정하기 위해 보여 준다.

python show_wrong_s.py [--name s_baseline] [--method emb] [--k 20]
정답 도구가 후보에 있는데 틀린 문제를 먼저, 정답 도구가 후보에 하나도 없는 문제를 뒤에 보여 준다.
정답 밖 도구를 불렀으면 그 도구의 설명(앞 150자)을 같이 적는다. 판정은 보여 주지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run_eval_e import load_pool, load_tasks  # noqa: E402
from run_eval_s import candidates, load_rankings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="s_baseline")
ap.add_argument("--method", default="emb")
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--max-question", type=int, default=500)
ap.add_argument("--max-desc", type=int, default=200)
args = ap.parse_args()

annotations = json.loads((HERE / "data" / "livemcpbench" / "all_annotations.json").read_text(encoding="utf-8"))
steps_of = {a["task_id"]: (a.get("Annotator Metadata") or {}).get("Steps", "") for a in annotations}

pool = load_pool(HERE / "data")
tasks = {t["id"]: t for t in load_tasks(HERE / "data", pool)}
rankings = load_rankings(args.method)
rows = [json.loads(l) for l in (HERE / "results" / f"{args.name}.jsonl").read_text(encoding="utf-8").splitlines()]
rows = [r for r in rows if r["method"] == args.method and r["k"] == args.k and not r["correct"]]


def short(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "..."


rows.sort(key=lambda r: (not r["in_list"], r["category"], r["id"]))
n = 0
section = None
for r in rows:
    if r["in_list"] != section:
        section = r["in_list"]
        print("\n" + "=" * 70)
        print("정답 도구가 후보에 있는데 틀린 문제" if section else "정답 도구가 후보에 하나도 없는 문제")
        print("=" * 70)
    n += 1
    cand = candidates(rankings, r["id"], args.k)
    gold = set(r["gold"])
    print(f"\n[{n}] {r['id'][:8]}  {r['category']}")
    print("  질문:", short(tasks[r["id"]]["question"], args.max_question))
    steps = steps_of.get(r["id"])
    if steps:
        print("  주석자가 적은 풀이 단계:", short(steps, 400))
    print("  정답 도구:")
    for g in r["gold"]:
        print(f"    - {g}{'(후보에 있음)' if g in cand else '(후보에 없음)'}: {short(pool.get(g, {}).get('description'), args.max_desc) or '(설명 없음)'}")
    if not r["called"]:
        print("  부른 도구: (호출 없음)")
    else:
        print("  부른 도구:", ", ".join(f"{c}{'[정답]' if c in gold else '[정답 밖]'}" for c in r["called"]))
        for c in dict.fromkeys(r["called"]):
            if c not in gold:
                print(f"    - {c}: {short(pool.get(c, {}).get('description'), args.max_desc) or '(설명 없음)'}")
print(f"\n보여 준 문제 {n}개 ({args.method}, k={args.k})")
