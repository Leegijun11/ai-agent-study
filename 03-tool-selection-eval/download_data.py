"""03 도구 선택 평가: 벤치마크 데이터를 내려받는다 (표준 라이브러리만 사용).

- BFCL (Apache-2.0): Hugging Face 데이터셋 gorilla-llm/Berkeley-Function-Calling-Leaderboard
- LiveMCPBench (Apache-2.0): GitHub icip-cas/LiveMCPBench

데이터는 저장소에 올리지 않고 data/ 폴더(.gitignore에 포함)에 받는다.
README의 숫자는 2026-12-24에 받은 파일 기준이다. 두 곳 모두 main 브랜치를 받으므로,
나중에 원본이 바뀌면 summarize_data.py 결과가 README와 달라질 수 있다.

사용법: python 03-tool-selection-eval/download_data.py [--out 폴더]
"""
import argparse
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
GH = "https://raw.githubusercontent.com/icip-cas/LiveMCPBench/main"

# 개발용(BFCL): 문제 파일. 정답 파일(possible_answer)은 아래 ANSWERS에 있는 것만 존재한다.
BFCL_QUESTIONS = [
    "simple", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
]
# irrelevance 계열은 "아무 도구도 부르면 안 됨"이 정답이라 정답 파일이 없다.
BFCL_ANSWERS = [
    "simple", "multiple", "parallel", "parallel_multiple",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
]


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  건너뜀(이미 있음): {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as res:
        data = res.read()
    dest.write_bytes(data)
    print(f"  받음: {dest.relative_to(dest.parents[1]) if len(dest.parents) > 1 else dest.name} ({len(data):,} bytes)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=here / "data")
    out = parser.parse_args().out

    print("[BFCL] 문제 파일")
    for name in BFCL_QUESTIONS:
        fetch(f"{HF}/BFCL_v3_{name}.json", out / "bfcl" / f"BFCL_v3_{name}.json")
    print("[BFCL] 정답 파일")
    for name in BFCL_ANSWERS:
        fetch(f"{HF}/possible_answer/BFCL_v3_{name}.json", out / "bfcl" / "possible_answer" / f"BFCL_v3_{name}.json")

    print("[LiveMCPBench] 문제와 정답 도구 목록")
    fetch(f"{GH}/annotated_data/all_annotations.json", out / "livemcpbench" / "all_annotations.json")
    print("[LiveMCPBench] 도구 정의(설명, 입력 규격)")
    fetch(f"{GH}/tools/LiveMCPTool/tools.json", out / "livemcpbench" / "tools.json")
    print(f"\n완료: {out}")


if __name__ == "__main__":
    main()
