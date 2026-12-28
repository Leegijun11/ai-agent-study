"""E 결과에서 틀린 문제를 질문, 정답 도구, 모델이 부른 도구와 함께 보여 준다 (직접 읽고 판정하기 위한 것).

python show_wrong_e.py [--name e_baseline]
둘 중 한 크기라도 틀린 문제만 보여 주고, 문제마다 20개일 때와 50개일 때 부른 도구를 나란히 적는다.
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="e_baseline")
args = ap.parse_args()

annotations = json.loads((HERE / "data" / "livemcpbench" / "all_annotations.json").read_text(encoding="utf-8"))
question = {a["task_id"]: a["Question"] for a in annotations}
rows = [json.loads(line) for line in (HERE / "results" / f"{args.name}.jsonl").read_text(encoding="utf-8").splitlines()]
by = {(r["id"], r["size"]): r for r in rows}
ids = sorted({r["id"] for r in rows}, key=lambda i: (by[(i, 20)]["category"], i))
shown = 0
for i in ids:
    a, b = by[(i, 20)], by[(i, 50)]
    if a["correct"] and b["correct"]:
        continue
    shown += 1
    print(f"\n[{shown}] {i[:8]}  {a['category']}   20개: {'맞음' if a['correct'] else '틀림'} / 50개: {'맞음' if b['correct'] else '틀림'}")
    print("  질문:", question[i])
    print("  정답 도구:", a["gold"])
    print("  20개에서 부른 도구:", a["called"])
    print("  50개에서 부른 도구:", b["called"])
print(f"\n보여 준 문제 {shown}개")
