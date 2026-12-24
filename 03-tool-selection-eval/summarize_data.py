"""03 도구 선택 평가: 내려받은 데이터를 읽어 README에 적은 숫자를 다시 계산한다.

사용법: python 03-tool-selection-eval/summarize_data.py [--data 폴더]
(먼저 download_data.py로 데이터를 받아야 한다.)
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

BFCL_CATEGORIES = [
    "simple", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
]


def read_jsonl(path: Path) -> list[dict]:
    """BFCL 파일은 .json 확장자지만 한 줄에 JSON 하나씩 들어 있다."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_bfcl(root: Path) -> None:
    print("[BFCL] 범주별 문제 수와 문제당 도구 수, 정답 파일 유무")
    print(f"  {'범주':24s} {'문제 수':>6s} {'도구 수(최소/평균/최대)':>22s}  정답 파일")
    for name in BFCL_CATEGORIES:
        rows = read_jsonl(root / "bfcl" / f"BFCL_v3_{name}.json")
        sizes = [len(r.get("function", [])) for r in rows]
        has_answer = (root / "bfcl" / "possible_answer" / f"BFCL_v3_{name}.json").exists()
        stat = f"{min(sizes)}/{sum(sizes) / len(sizes):.1f}/{max(sizes)}"
        print(f"  {name:24s} {len(rows):6d} {stat:>22s}  {'있음' if has_answer else '없음'}")


def summarize_livemcpbench(root: Path) -> None:
    print("\n[LiveMCPBench] 도구 풀과 정답 도구")
    servers = json.loads((root / "livemcpbench" / "tools.json").read_text(encoding="utf-8"))
    tools: dict[str, dict] = {}
    duplicates = 0
    for server in servers:
        for block in server["tools"].values():  # 서버마다 {키: {"tools": [...]}} 구조
            for tool in block.get("tools", []):
                if tool["name"] in tools:
                    duplicates += 1
                tools[tool["name"]] = tool
    empty = sum(1 for t in tools.values() if not (t.get("description") or "").strip())
    lengths = [len(t.get("description") or "") for t in tools.values()]
    print(f"  서버 {len(servers)}개, 이름 기준 도구 {len(tools)}개 (이름이 겹친 것 {duplicates}건, 설명이 빈 것 {empty}개)")
    print(f"  설명 길이(글자 수) 중앙값 {statistics.median(lengths)}, 최대 {max(lengths)}")

    annotations = json.loads((root / "livemcpbench" / "all_annotations.json").read_text(encoding="utf-8"))
    gold_per_task = []
    for task in annotations:
        names = []
        for line in task["Annotator Metadata"].get("Tools", "").split("\n"):
            match = re.match(r"\s*\d+\.\s*(.+)", line)
            if match:
                names.append(match.group(1).strip())
        gold_per_task.append(names)
    gold = [name for names in gold_per_task for name in names]
    found = sum(name in tools for name in gold)
    with_gold = [names for names in gold_per_task if names]
    covered = sum(all(name in tools for name in names) for names in with_gold)
    categories = sorted({task["category"] for task in annotations})
    print(f"  문제 {len(annotations)}개, 분야 {categories}")
    print(f"  정답 도구 {len(gold)}개 중 풀에서 이름으로 찾은 것 {found}개 ({found / len(gold):.0%})")
    print(f"  정답 도구가 전부 풀에 있는 문제 {covered}개 / {len(with_gold)}개")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    root = parser.parse_args().data
    summarize_bfcl(root)
    summarize_livemcpbench(root)


if __name__ == "__main__":
    main()
