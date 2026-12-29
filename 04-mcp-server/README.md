# 04. 직접 만든 MCP 서버와 LLM, 작은 화면

Tellus 과제의 회사 데이터(Slack, PR, 문서, 회의록, URL)를 읽는 **MCP 서버**를 직접 만들고, LLM이 그 서버의 도구를 불러 질문에 답하는 구조를 작은 화면까지 붙여 완성한 기록입니다.

```
브라우저(입력창/출력창) --HTTP--> app.py(LLM 호출 루프 = MCP 클라이언트) --stdio--> server.py(MCP 서버) --> 말뭉치
```

## 구성

| 파일 | 역할 |
|---|---|
| `corpus.py` | 말뭉치 한 제품을 읽어 조회 기능 제공. 직접 구현한 BM25 검색(RAG의 검색 부분) 포함. 쓰면 안 되는 `team`/`customers`는 읽자마자 버림 |
| `tools.py` | MCP 도구 7개: `search_slack`(BM25 검색), `read_slack_day`, `list_prs`, `get_pr`, `list_records`, `get_record`, `submit_answer`(채점 실험용). 결과 글자 수 제한과 쪽 나누기 |
| `server.py` | 도구와 함께 **자료(resource)** `tellus://record/{id}`, **질문 틀(prompt)** `review_document`를 내놓는 MCP 서버(stdio). 제품은 모델이 아니라 서버를 띄울 때 환경변수로 정함 |
| `app.py` | 화면과 LLM 루프. 질문을 받아 서버에 연결하고, 모델이 도구를 부르면 서버가 실행해 결과를 돌려주는 과정을 반복. 도구 호출 기록을 화면에 같이 보여 줌 |
| `test_*.py` | LLM 없이 도는 시험(서버, 화면, 루프) |

## 실행

```
pip install -r ../requirements.txt        # ../.env 에 OPENAI_API_KEY
python app.py                              # http://localhost:8765
python test_server.py ; python test_app.py # 무료 시험
```

데이터는 `data/herb/`에 복사해 두었고 **git에는 올리지 않습니다**(Tellus 과제 데이터). 다른 곳에 있으면 `HERB_DIR`로 지정합니다.

## 해 본 것

- 질문 `SearchFlow에서 다국어 지원과 관련된 PR을 찾아 줘`: 모델이 `list_prs`로 검색하고 `get_pr`로 두 PR(#7, #29)의 세부를 읽어 답했습니다.
- 질문 `What does HTTP 404 mean?`: 도구를 부르지 않고 바로 답했습니다.
- 한 번 쓴 도구 호출은 화면 아래에 남아서, 모델이 서버의 도구를 어떻게 쓰는지 눈으로 볼 수 있습니다.

## 먼저 해 본 측정 (기록만 남김)

도구 세트를 바꿔 가며 질문 92개로 정확도를 재는 실험을 먼저 했습니다([DESIGN.md](DESIGN.md)). 결론은 **값을 내야 하는 문제 34개 중 3~5개만 정확히 맞았고, 도구 세트에 따른 차이는 구분하지 못했다**입니다. 질문과 정답이 애매한 데이터(같은 주제의 PR이 여럿인데 정답에는 일부만 들어 있음)라서 점수를 올리는 작업은 의미가 적다고 판단해 되돌렸고, 그때의 수정 코드와 결과는 git 기록(`c8ab5f6`)에만 남아 있습니다. 이 폴더의 `run_agent.py`, `scorer.py`, `build_questions.py`는 그 첫 측정용 코드입니다.

## 한계

- 서버는 읽기 전용이고 로컬 stdio입니다. 인증이나 배포는 다루지 않았습니다.
- 검색은 BM25뿐이라 의미 검색(임베딩)은 없습니다.
- 모델 하나(gpt-6-luna)로, 질문마다 한 번씩만 확인했습니다. 정확도를 보장하지 않습니다.
