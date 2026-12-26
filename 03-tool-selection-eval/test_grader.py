"""채점기 자체 시험 (LLM을 부르지 않는다).

1) 정답에서 "완벽한 응답"을 만들어 채점하면 모두 맞아야 한다.
2) 그 응답을 일부러 망가뜨리면(이름 바꿈, 필수 입력값 삭제, 값 변경, 엉뚱한 입력값 추가, 호출 삭제, 호출 없음) 모두 틀려야 한다.
3) 병렬 호출은 순서를 바꿔도 맞아야 한다.

이것은 채점기가 스스로 일관적인지만 확인한다. BFCL 공식 채점과 같은 결과를 내는지는 별도로 대조해야 한다.

사용법: python 03-tool-selection-eval/test_grader.py [--data 폴더]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

from grader import as_alternatives, grade, is_gradeable

CATEGORIES = [
    "simple", "multiple", "parallel", "parallel_multiple",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


OMIT = object()  # '값 없음(생략)'과 JSON null(None)을 구분하려는 표시


def realize_alt(alt):
    """허용 값 하나를 실제 값으로 만든다. 사전 안의 값들은 다시 "허용 값 목록"이다."""
    if isinstance(alt, dict):
        return {k: v for k, v in ((k, realize(vs)) for k, vs in alt.items()) if v is not OMIT}
    if isinstance(alt, list):
        return [realize_alt(x) for x in alt]
    return alt


def realize(alternatives: list):
    """허용 값 목록에서 실제로 쓸 값 하나를 만든다. 선택 입력값뿐이면 OMIT(생략)."""
    for alt in as_alternatives(alternatives):
        if alt != "":
            return realize_alt(alt)
    return OMIT


def perfect_calls(ground_truth: list[dict]) -> list[dict]:
    calls = []
    for gold_call in ground_truth:
        (name, params), = gold_call.items()
        args = {}
        for key, alternatives in params.items():
            value = realize(alternatives)
            if value is not OMIT:
                args[key] = value
        calls.append({"name": name, "arguments": args})
    return calls


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    root = parser.parse_args().data / "bfcl"

    total_ok = True
    print(f"{'범주':24s} {'문제':>5s} {'정답 응답':>8s} {'이름 바꿈':>8s} {'필수 삭제':>8s} {'값 변경':>7s} {'입력값 추가':>9s} {'호출 없음':>8s} {'순서 바꿈':>8s} {'호출 삭제':>8s}")
    for cat in CATEGORIES:
        questions = read_jsonl(root / f"BFCL_v3_{cat}.json")
        answers = {r["id"]: r["ground_truth"] for r in read_jsonl(root / "possible_answer" / f"BFCL_v3_{cat}.json")}
        skipped = 0
        n = ok_perfect = bad_rename = bad_drop = bad_change = bad_extra = bad_empty = ok_reorder = bad_remove = 0
        n_drop = n_change = n_multi = 0
        for q in questions:
            gt = answers.get(q["id"])
            # 정답이 없거나(live_multiple의 id 불일치 1개: 문제 1052-79-0, 정답 1052-279-0) 정답 형식이 불분명하면 제외
            if gt is None or not is_gradeable(gt):
                skipped += 1
                continue
            perfect = perfect_calls(gt)
            n += 1
            ok_perfect += grade(perfect, gt)

            wrong = copy.deepcopy(perfect)
            wrong[0]["name"] += "_x"
            bad_rename += not grade(wrong, gt)

            required = [k for k, alts in list(gt[0].values())[0].items() if "" not in as_alternatives(alts) and k in perfect[0]["arguments"]]
            if required:
                n_drop += 1
                wrong = copy.deepcopy(perfect)
                del wrong[0]["arguments"][required[0]]
                bad_drop += not grade(wrong, gt)

                n_change += 1
                wrong = copy.deepcopy(perfect)
                wrong[0]["arguments"][required[0]] = {"__changed__": 987654321}
                bad_change += not grade(wrong, gt)

            wrong = copy.deepcopy(perfect)
            wrong[0]["arguments"]["__not_a_param__"] = 1
            bad_extra += not grade(wrong, gt)

            bad_empty += not grade([], gt)

            if len(perfect) > 1:
                n_multi += 1
                ok_reorder += grade(list(reversed(perfect)), gt)
                bad_remove += not grade(perfect[:-1], gt)

        checks = [
            (ok_perfect, n), (bad_rename, n), (bad_drop, n_drop), (bad_change, n_change),
            (bad_extra, n), (bad_empty, n), (ok_reorder, n_multi), (bad_remove, n_multi),
        ]
        total_ok &= all(a == b for a, b in checks)
        cells = [f"{a}/{b}" for a, b in checks]
        note = f"  (채점 불가로 제외 {skipped}개)" if skipped else ""
        print(f"{cat:24s} {n:5d} " + " ".join(f"{c:>8s}" for c in cells) + note)

    # 관련 도구가 없는 문제: 호출이 없어야 맞다
    assert grade([], []) and not grade([{"name": "f", "arguments": {}}], [])
    print("\n관련 도구 없음(정답이 빈 목록): 호출 없음 -> 맞음, 호출 있음 -> 틀림  확인")
    print("\n결과:", "모든 시험 통과 (각 칸의 분자 = 분모)" if total_ok else "실패한 칸이 있음 (분자 != 분모)")
    sys.exit(0 if total_ok else 1)


if __name__ == "__main__":
    main()
