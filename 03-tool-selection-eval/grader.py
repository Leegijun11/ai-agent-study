"""03 도구 선택 평가: BFCL 정답과 LLM의 도구 요청을 비교하는 채점기.

BFCL의 공식 채점(bfcl-eval)을 단순하게 다시 쓴 것이다. 같은 결과가 나오는지는
아직 공식 도구와 대조하지 않았다(자기 정답으로 하는 자체 시험은 test_grader.py).

용어
- 호출(call): {"name": 도구 이름, "arguments": {입력값 이름: 값}}
- 정답(gold): BFCL의 ground_truth. 호출 목록이고, 호출 하나는 {도구 이름: {입력값 이름: [허용 값 목록]}}.
  허용 값 목록에 ""가 들어 있으면 그 입력값은 생략해도 된다(선택 입력값).
- 정답이 비어 있는 문제(irrelevance 계열)는 아무 도구도 부르지 않아야 맞다.

채점 규칙 (엄격한 쪽으로 단순화)
1. 호출 개수가 정답과 같아야 한다.
2. 호출은 순서와 상관없이 하나씩 짝지을 수 있으면 맞다(병렬 호출).
3. 호출 하나는 도구 이름이 같고, 정답에 없는 입력값이 없고, 필수 입력값이 모두 허용 값 안에 있어야 한다.
4. 값 비교: 문자열은 소문자로 바꾸고 공백과 일부 기호를 뺀 뒤 비교, 숫자는 5와 5.0을 같게 본다.
"""
import re

_STRIP = re.compile(r"[\s,./\-_*^()'\"]")  # 비교할 때 무시하는 문자


def to_api_name(name: str) -> str:
    """BFCL 도구 이름에는 점(.)이 있는데 OpenAI API는 허용하지 않아 밑줄로 바꿔 보낸다."""
    return name.replace(".", "_")


def _norm_str(s: str) -> str:
    return _STRIP.sub("", s.lower())


def _scalar_equal(pred, alt) -> bool:
    if isinstance(pred, bool) or isinstance(alt, bool):
        return isinstance(pred, bool) and isinstance(alt, bool) and pred == alt
    if isinstance(pred, (int, float)) and isinstance(alt, (int, float)):
        return float(pred) == float(alt)
    if isinstance(pred, str) and isinstance(alt, str):
        return _norm_str(pred) == _norm_str(alt)
    return pred == alt


def _match_alt(pred, alt) -> bool:
    """허용 값 하나(alt)와 LLM이 낸 값(pred)이 같은가."""
    if isinstance(alt, dict):
        return isinstance(pred, dict) and _match_args(pred, alt)
    if isinstance(alt, list):
        return isinstance(pred, list) and len(pred) == len(alt) and all(_match_alt(p, a) for p, a in zip(pred, alt))
    return _scalar_equal(pred, alt)


def _match_value(pred, alternatives: list) -> bool:
    return any(_match_alt(pred, alt) for alt in alternatives if alt != "")


def as_alternatives(value) -> list:
    """허용 값 목록으로 본다. 목록이 아니라 값 하나가 적힌 경우(live_multiple 1문제)는 [값]으로 본다."""
    return value if isinstance(value, list) else [value]


def _match_args(pred_args: dict, gold_args: dict) -> bool:
    """gold_args: {입력값 이름: [허용 값 목록]}. 정답에 없는 입력값이 있으면 틀림."""
    if any(k not in gold_args for k in pred_args):
        return False
    for key, raw in gold_args.items():
        alternatives = as_alternatives(raw)
        optional = "" in alternatives
        if key not in pred_args:
            if optional:
                continue
            return False
        if not _match_value(pred_args[key], alternatives):
            return False
    return True


def _match_call(pred: dict, gold_call: dict) -> bool:
    (gold_name, gold_args), = gold_call.items()
    return pred["name"] == gold_name and _match_args(pred["arguments"], gold_args)


def _assign(preds: list[dict], golds: list[dict], used: set[int], i: int) -> bool:
    """정답 호출 i번부터 LLM 호출을 하나씩 짝짓는다(순서 무관, 되돌아가며 탐색)."""
    if i == len(golds):
        return True
    for j, pred in enumerate(preds):
        if j not in used and _match_call(pred, golds[i]):
            used.add(j)
            if _assign(preds, golds, used, i + 1):
                return True
            used.discard(j)
    return False


def is_gradeable(ground_truth: list[dict]) -> bool:
    """정답에 "허용 값 목록이 빈 입력값"이 있으면 채점하지 않는다.

    BFCL live_simple의 2개 문제(7개 입력값)에서 허용 값 목록이 []로 비어 있다. 빈 목록 값
    하나를 뜻하는 오타로 보이지만 확인할 수 없어서, 추측하지 않고 제외한다.
    """
    return all(alternatives != [] for call in ground_truth for params in call.values() for alternatives in params.values())


def grade(calls: list[dict], ground_truth: list[dict]) -> bool:
    """calls: LLM이 낸 호출 목록, ground_truth: 정답 호출 목록(비어 있으면 호출하면 안 됨)."""
    if not ground_truth:
        return len(calls) == 0
    if len(calls) != len(ground_truth):
        return False
    return _assign(calls, ground_truth, set(), 0)


def calls_from_message(message, name_map: dict[str, str] | None = None) -> list[dict]:
    """OpenAI 응답 메시지에서 도구 요청을 꺼내 호출 목록으로 바꾼다.

    name_map: API 이름(밑줄) -> 원래 BFCL 이름(점). 없으면 이름을 그대로 둔다.
    입력값 JSON을 해석하지 못하면 빈 입력값이 아니라 그대로 틀리게 되도록 None 값을 넣는다.
    """
    import json

    out = []
    for call in getattr(message, "tool_calls", None) or []:
        name = call.function.name
        if name_map:
            name = name_map.get(name, name)
        try:
            args = json.loads(call.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args = {"__unparsable__": None}
        out.append({"name": name, "arguments": args})
    return out
