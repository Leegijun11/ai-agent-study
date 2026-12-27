"""두 실행 결과를 같은 문제끼리 짝지어 비교한다 (기준 대 새 조건).

사용: python compare_runs.py results/dev_baseline.jsonl results/hint_percent.jsonl
- 문제마다 첫 반복(repeat 0)의 맞음/틀림만 쓴다.
- 고쳐짐(틀림->맞음), 망가짐(맞음->틀림) 개수를 세고, 바뀐 문제만 있는 부호 검정(정확 이항검정, 양측)을 낸다.
- 바뀐 문제 목록을 같이 보여 준다. 숫자보다 어떤 문제가 바뀌었는지가 더 중요하다.
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path


def load(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows if r["repeat"] == 0 and r["error"] is None}


def sign_test(fixed: int, broken: int) -> float:
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    args = ap.parse_args()
    a, b = load(args.base), load(args.new)
    ids = sorted(set(a) & set(b))
    print(f"짝지은 문제 {len(ids)}개 (기준만 {len(set(a) - set(b))}, 새 조건만 {len(set(b) - set(a))})\n")
    print(f"{'범주':20s} {'문제':>4s} {'기준':>6s} {'새':>6s} {'고쳐짐':>6s} {'망가짐':>6s}")
    tf = tb = 0
    for cat in sorted({a[i]["category"] for i in ids}):
        c = [i for i in ids if a[i]["category"] == cat]
        fixed = [i for i in c if not a[i]["correct"] and b[i]["correct"]]
        broken = [i for i in c if a[i]["correct"] and not b[i]["correct"]]
        ba, bb = sum(a[i]["correct"] for i in c), sum(b[i]["correct"] for i in c)
        print(f"{cat:20s} {len(c):4d} {ba / len(c) * 100:5.1f}% {bb / len(c) * 100:5.1f}% {len(fixed):6d} {len(broken):6d}")
        tf, tb = tf + len(fixed), tb + len(broken)
    ba, bb = sum(a[i]["correct"] for i in ids), sum(b[i]["correct"] for i in ids)
    print(f"{'전체':20s} {len(ids):4d} {ba / len(ids) * 100:5.1f}% {bb / len(ids) * 100:5.1f}% {tf:6d} {tb:6d}")
    print(f"\n부호 검정 p = {sign_test(tf, tb):.3f} (고쳐짐 {tf} 대 망가짐 {tb}; 바뀐 문제 {tf + tb}개만 사용)")
    for label, want in (("고쳐진 문제", (False, True)), ("망가진 문제", (True, False))):
        got = [i for i in ids if (a[i]["correct"], b[i]["correct"]) == want]
        print(f"\n{label} ({len(got)}개): " + ", ".join(got))


if __name__ == "__main__":
    main()
