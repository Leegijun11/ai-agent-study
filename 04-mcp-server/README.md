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

## Claude Code(호스트)에 연결해 보기

같은 `server.py`를 내 화면이 아니라 Claude Code에 붙여서 도구가 불리는지만 확인했습니다. 서버 코드는 바꾸지 않았고, 서버를 켜는 명령을 Claude Code에 등록하는 것이 전부입니다.

```
claude mcp add records -e PRODUCT=SearchFlow -- <venv>\Scripts\python.exe <repo>\04-mcp-server\server.py
```

1. 등록 뒤 `/mcp`에서 `records`가 Local 서버로 `Connected`로 보입니다.

   ![MCP 서버 목록](result/host_1_mcp_list.png)

2. `records`를 열면 서버가 내놓은 도구 7개가 그대로 보입니다.

   ![도구 목록](result/host_2_tools.png)

3. 질문 `SearchFlow에서 다국어 지원과 관련된 PR을 찾아 줘`를 하면 Claude Code가 `list_prs`를 여러 검색어로 부르고 `get_pr`로 세부를 읽습니다. (도구 결과 중 작성자 ID와 다른 저장소 기록이 보이는 줄은 가렸습니다.)

   ![도구 호출 1](result/host_3_calls_1.png)
   ![도구 호출 2](result/host_4_calls_2.png)

4. 호출 결과를 표로 정리해 답했습니다. (작성자 열은 가렸습니다.)

   ![답변](result/host_5_answer.png)

확인한 것은 여기까지입니다. 서버가 내놓는 자료(`@`로 불러오기)와 질문 틀(`review_document`)이 Claude Code에서 어떻게 보이는지는 확인하지 않았습니다. 답의 정확도도 확인하지 않았습니다(요약 문장은 8건이라고 했지만 표에는 PR이 9개).

## 먼저 해 본 측정과, 성능 튜닝을 더 하지 않은 이유

도구 세트를 바꿔 가며 질문 92개로 정확도를 재는 실험을 먼저 했습니다([DESIGN.md](DESIGN.md)). 값을 내야 하는 문제 34개 중 3~5개만 정확히 맞았고, 도구 세트에 따른 차이는 구분하지 못했습니다. 점수를 올리는 수정도 몇 번 해 봤지만(기록은 git `c8ab5f6`) 되돌렸습니다. 이유는 이렇습니다.

- **이 프로젝트의 목적은 정확도가 아니라** MCP 서버, 클라이언트(LLM 루프), 화면이 이어지는 구조를 직접 만들어 보는 것입니다.
- **질문과 정답이 애매한 데이터입니다.** 같은 주제의 PR이 여럿인데 정답에는 일부만 들어 있어서, 모델이 질문에 맞는 PR을 골라도 틀린 것으로 채점됩니다.
- **더 올려도 의미가 약합니다.** 정답을 보고 규칙을 만들어 같은 문항으로 다시 재면 점수는 오르지만, 이 데이터에 맞춘 것이라 실제 사용 정확도를 말해 주지 못합니다. 올릴 수 있었던 부분도 거절이 늘어서 오른 점수였습니다.

그래서 정확도는 보장하지 않고, 실제 사용 데이터가 쌓이면 그 데이터로 다시 재서 고치는 것을 전제로 합니다.

## 한계

- 서버는 읽기 전용이고 로컬 stdio입니다. 인증이나 배포는 다루지 않았습니다.
- 검색은 BM25뿐이라 의미 검색(임베딩)은 없습니다.
- 모델 하나(gpt-6-luna)로, 질문마다 한 번씩만 확인했습니다. 정확도를 보장하지 않습니다.
