"""화면(app.py)의 무료 시험: 가짜 모델로 MCP 서버에 실제 연결해 루프와 HTTP를 확인한다. 실행: python test_app.py"""
import asyncio
import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace as NS

import app

passed = 0


def check(cond, label):
    global passed
    if not cond:
        raise AssertionError(label)
    passed += 1
    print(f"ok  {label}")


class FakeClient:
    def __init__(self):
        self.requests = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.requests.append(kw)
        done = sum(m["role"] == "tool" for m in kw["messages"])
        use = lambda msg: NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=50, completion_tokens=5))
        if "general" in kw["messages"][1]["content"]:
            return use(NS(content="It means not found.", tool_calls=None))
        if done == 0:
            call = NS(id="c0", function=NS(name="list_prs", arguments=json.dumps({"status": "open"})))
            return use(NS(content=None, tool_calls=[call]))
        return use(NS(content="열린 PR을 찾았습니다.", tool_calls=None))


async def main():
    client = FakeClient()
    out = await app.ask_question("open PRs?", "SearchFlow", client)
    check(out["answer"] == "열린 PR을 찾았습니다." and len(out["calls"]) == 1, "질문 하나: 도구를 부르고 답을 돌려준다")
    check(out["calls"][0]["name"] == "list_prs" and out["calls"][0]["result_chars"] > 0, "호출 기록에 이름과 결과 길이가 남는다")
    names = [t["function"]["name"] for t in client.requests[0]["tools"]]
    check(len(names) == 6 and "submit_answer" not in names, "화면에서는 submit_answer를 모델에게 보이지 않는다(도구 6개)")
    check(out["usage"] == {"in": 100, "out": 10}, "토큰 합산")
    gen = await app.ask_question("general question", "SearchFlow", FakeClient())
    check(gen["answer"] == "It means not found." and gen["calls"] == [], "도구가 필요 없으면 부르지 않고 답한다")

    server = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(FakeClient()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def request(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request(method, path, body=json.dumps(body) if body else None, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode("utf-8")

    status, page = await asyncio.to_thread(request, "GET", "/")
    check(status == 200 and "입력창" in page and "출력창" in page and "<option>SearchFlow</option>" in page, "화면: 입력창과 출력창, 제품 목록")
    status, body = await asyncio.to_thread(request, "POST", "/ask", {"question": "open PRs?", "product": "SearchFlow"})
    check(status == 200 and json.loads(body)["answer"] == "열린 PR을 찾았습니다.", "HTTP: /ask가 답을 돌려준다")
    status, body = await asyncio.to_thread(request, "POST", "/ask", {"question": "", "product": "SearchFlow"})
    check("error" in json.loads(body), "HTTP: 빈 질문은 오류 문장")
    status, body = await asyncio.to_thread(request, "POST", "/ask", {"question": "x", "product": "Nope"})
    check("error" in json.loads(body), "HTTP: 모르는 제품은 오류 문장")
    server.shutdown()


asyncio.run(main())
print(f"\n{passed}개 통과")
