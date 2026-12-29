"""04의 작은 화면: 입력창에 질문을 쓰면 LLM이 MCP 서버의 도구를 불러 찾아 보고 출력창에 답을 보여 준다.

실행:  python app.py          (브라우저에서 http://localhost:8765)
구조:  브라우저 -- HTTP --> app.py(LLM 호출 루프, MCP 클라이언트) -- stdio --> server.py(MCP 서버, 도구 7개) -- 말뭉치
도구를 몇 번, 무엇을 불렀는지 화면 아래에 같이 보여 준다 (MCP가 실제로 쓰이는 모습을 보려는 것).
"""
import argparse
import asyncio
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
PRODUCTS = ["AnomalyForce", "AutoTuneForce", "EdgeForce", "ForecastForce", "SearchFlow", "SearchForce"]
MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna")
MAX_STEPS = 10
SYSTEM_PROMPT = (
    "You answer questions about one software product using tools that read its company records "
    "(Slack messages, pull requests, documents, meeting transcripts, shared URLs).\n"
    "- If a question can be answered without those records, answer it directly in plain text and call no tool.\n"
    "- Otherwise search with the tools before answering; do not guess.\n"
    "- Reply in the language of the question, briefly, and name the record ids or links you relied on.\n"
    "- If the records do not contain the answer, say so plainly."
)
PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><title>MCP 데모</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:24px auto;padding:0 12px;color:#222}
 h1{font-size:18px} label{font-size:13px;color:#555}
 select,textarea,button{font:inherit} textarea{width:100%;height:84px;box-sizing:border-box;padding:8px}
 button{padding:8px 18px;margin-top:6px;cursor:pointer}
 .box{border:1px solid #bbb;border-radius:6px;padding:12px;min-height:90px;white-space:pre-wrap;background:#fafafa}
 .out{margin-top:16px} .log{margin-top:12px;font-size:12px;color:#444}
 .log div{border-left:3px solid #8ab;padding:3px 8px;margin:4px 0;background:#f2f6f8;word-break:break-all}
</style>
<h1>사내 기록 질문하기 (MCP 서버 + LLM)</h1>
<label>제품 <select id="product">__OPTIONS__</select></label>
<div style="margin-top:8px"><label>입력창</label>
<textarea id="q" spellcheck="false" placeholder="예: SearchFlow에서 다국어 지원과 관련된 PR을 찾아 줘"></textarea></div>
<button id="go">질문하기</button> <span id="state" style="font-size:13px;color:#777"></span>
<div class="out"><label>출력창</label><div class="box" id="answer"></div></div>
<div class="log"><label>도구 호출 기록</label><div id="calls"></div></div>
<script>
const $=id=>document.getElementById(id);
async function ask(){
  const q=$('q').value.trim(); if(!q) return;
  $('go').disabled=true; $('state').textContent='찾는 중...'; $('answer').textContent=''; $('calls').innerHTML='';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q,product:$('product').value})});
    const d=await r.json();
    $('answer').textContent=d.error?('오류: '+d.error):d.answer;
    (d.calls||[]).forEach((c,i)=>{const e=document.createElement('div');
      e.textContent=(i+1)+'. '+c.name+' '+JSON.stringify(c.args)+' -> '+c.result_chars+'자 | '+c.preview;$('calls').appendChild(e);});
    $('state').textContent=d.error?'':('도구 호출 '+(d.calls||[]).length+'번, 입력 '+d.usage.in+' / 출력 '+d.usage.out+' 토큰');
  }catch(e){$('answer').textContent='오류: '+e;}
  $('go').disabled=false;
}
$('go').onclick=ask;
$('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))ask();});
</script></html>"""


def to_openai_tools(mcp_tools) -> list[dict]:
    # submit_answer는 채점 실험용 도구라 화면에서는 모델에게 보이지 않는다
    return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                              "parameters": t.input_schema}} for t in mcp_tools if t.name != "submit_answer"]


async def ask_question(question: str, product: str, client, model: str = MODEL, max_steps: int = MAX_STEPS) -> dict:
    """질문 하나: MCP 서버(stdio)에 연결해 LLM이 도구를 부르는 루프를 돌리고 답과 호출 기록을 돌려준다."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**os.environ, "PRODUCT": product, "TOOLSET": "B", "TOOL_MAX_CHARS": "3000", "PYTHONIOENCODING": "utf-8"}
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "server.py")], env=env, cwd=str(HERE))
    out = {"answer": "", "calls": [], "usage": {"in": 0, "out": 0}}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = to_openai_tools((await session.list_tools()).tools)
            for _ in range(max_steps):
                resp = await asyncio.to_thread(lambda: client.chat.completions.create(
                    model=model, messages=messages, tools=tools, temperature=0, reasoning_effort="none"))
                if resp.usage:
                    out["usage"]["in"] += resp.usage.prompt_tokens
                    out["usage"]["out"] += resp.usage.completion_tokens
                msg = resp.choices[0].message
                if not msg.tool_calls:
                    out["answer"] = msg.content or ""
                    return out
                messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in msg.tool_calls]})
                for c in msg.tool_calls:
                    try:
                        arguments = json.loads(c.function.arguments or "{}")
                        res = await session.call_tool(c.function.name, arguments)
                        text = "\n".join(getattr(x, "text", "") for x in res.content)
                        text = ("[tool error] " + text) if res.is_error else text
                    except Exception as e:  # 잘못된 인자 등은 모델에게 알려 다시 시도하게 한다
                        arguments, text = c.function.arguments, f"[tool error] {type(e).__name__}: {e}"
                    out["calls"].append({"name": c.function.name, "args": arguments, "result_chars": len(text),
                                         "preview": " ".join(text.split())[:140]})
                    messages.append({"role": "tool", "tool_call_id": c.id, "content": text})
            out["answer"] = f"(도구를 {max_steps}번 불렀지만 답을 정리하지 못했습니다. 질문을 더 좁혀 보세요.)"
    return out


def make_handler(client, model: str = MODEL):
    options = "".join(f'<option>{p}</option>' for p in PRODUCTS)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.replace("__OPTIONS__", options).encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                question, product = str(data.get("question", "")).strip(), data.get("product")
                if not question or product not in PRODUCTS:
                    raise ValueError("질문과 제품을 확인하세요")
                result = asyncio.run(ask_question(question, product, client, model))
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def log_message(self, *a):  # 콘솔을 조용하게
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(HERE.parent / ".env")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(OpenAI()))
    print(f"http://localhost:{args.port} 에서 열립니다 (끄려면 Ctrl+C)")
    server.serve_forever()


if __name__ == "__main__":
    main()
