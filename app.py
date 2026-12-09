from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from llm_router import generate_polished_response
from rag_engine import GroundedFinancialRAG, load_chunks_json

CHUNKS = load_chunks_json("data/chunks.json")
RAG = GroundedFinancialRAG(CHUNKS)

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Audit-Grade Financial & Treasury Intelligence</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f4f6f9; color: #1e293b; margin: 0; padding: 32px 16px; }
    .container { max-width: 840px; margin: 0 auto; background: #ffffff; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.06); padding: 32px; }
    h1 { margin: 0 0 8px; font-size: 24px; color: #0f172a; }
    .subtitle { color: #475569; margin: 0 0 20px; font-size: 15px; line-height: 1.5; }
    .badge-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 22px; }
    .badge { background: #e2e8f0; color: #334155; font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 999px; }
    .presets { margin-bottom: 18px; }
    .presets span { display: block; font-size: 13px; font-weight: 600; color: #64748b; margin-bottom: 8px; }
    .preset-btn { background: #f1f5f9; border: 1px solid #cbd5e1; color: #0f172a; padding: 7px 12px; border-radius: 6px; font-size: 13px; cursor: pointer; margin: 0 6px 8px 0; }
    .preset-btn:hover { background: #e2e8f0; }
    .input-group { display: flex; gap: 10px; margin-bottom: 24px; }
    input[type="text"] { flex: 1; padding: 12px 14px; font-size: 15px; border: 1px solid #cbd5e1; border-radius: 8px; outline: none; }
    button.primary { background: #2563eb; color: #ffffff; border: none; padding: 12px 22px; font-size: 15px; font-weight: 600; border-radius: 8px; cursor: pointer; }
    .result-box { border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; background: #f8fafc; display: none; }
    .meta-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .status { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
    .status.verified { color: #15803d; }
    .status.refused { color: #b45309; }
    .provider-tag { font-size: 12px; color: #475569; background: #e2e8f0; padding: 3px 8px; border-radius: 6px; font-weight: 600; }
    .answer-text { font-size: 15px; line-height: 1.65; color: #0f172a; margin-bottom: 14px; }
    .citations { display: flex; gap: 8px; flex-wrap: wrap; }
    .cite-tag { background: #dbeafe; color: #1e40af; font-family: monospace; font-size: 12px; padding: 4px 8px; border-radius: 6px; font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Financial Filings & Treasury Policy Assistant</h1>
    <p class="subtitle">Ask questions across Q3 financial highlights, credit covenants, FX hedging rules, and treasury policies. Answers are grounded in indexed filings with Groq Primary + Gemini Backup synthesis.</p>
    <div class="badge-row">
      <span class="badge">5 Corporate Documents Indexed</span>
      <span class="badge">Zero-Hallucination Refusal Gate</span>
      <span class="badge">Primary (Groq) + Backup (Gemini) Failover</span>
    </div>
    <div class="presets">
      <span>Click a sample client query:</span>
      <button class="preset-btn" onclick="askPreset('What is the maximum consolidated net leverage ratio allowed under the revolving credit facility?')">Credit Facility Leverage Limit</button>
      <button class="preset-btn" onclick="askPreset('When does a capital expenditure project require Audit & Risk Committee approval?')">Capex Approval Rule</button>
      <button class="preset-btn" onclick="askPreset('What hedge coverage band applies to committed forecasted FX cash flows for 0 to 6 months?')">FX Hedging Coverage Band</button>
      <button class="preset-btn" onclick="askPreset('What dividend per share was declared for Q4 2027?')">Test Out-of-Scope Refusal Gate</button>
    </div>
    <div class="input-group">
      <input type="text" id="questionInput" placeholder="Ask a question about company financials, covenants, or treasury policy..." onkeydown="if(event.key==='Enter') submitQuestion()" />
      <button class="primary" onclick="submitQuestion()">Ask Assistant</button>
    </div>
    <div class="result-box" id="resultBox">
      <div class="meta-bar">
        <div class="status" id="statusLabel"></div>
        <div class="provider-tag" id="providerLabel"></div>
      </div>
      <div class="answer-text" id="answerText"></div>
      <div class="citations" id="citationsRow"></div>
    </div>
  </div>
  <script>
    function askPreset(q) { document.getElementById('questionInput').value = q; submitQuestion(); }
    async function submitQuestion() {
      const q = document.getElementById('questionInput').value.trim();
      if (!q) return;
      const box = document.getElementById('resultBox');
      box.style.display = 'block';
      document.getElementById('statusLabel').textContent = 'Searching filings & synthesizing...';
      document.getElementById('providerLabel').textContent = '';
      document.getElementById('answerText').textContent = '';
      document.getElementById('citationsRow').innerHTML = '';

      const resp = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });
      const data = await resp.json();
      const statusEl = document.getElementById('statusLabel');
      statusEl.className = data.answered ? 'status verified' : 'status refused';
      statusEl.textContent = data.answered ? 'Verified from Corporate Documents' : 'Refusal Gate Triggered (No Unsupported Guessing)';
      document.getElementById('providerLabel').textContent = data.provider;
      document.getElementById('answerText').textContent = data.answer;
      (data.citations || []).forEach(c => {
        const tag = document.createElement('span');
        tag.className = 'cite-tag';
        tag.textContent = 'Source: ' + c;
        document.getElementById('citationsRow').appendChild(tag);
      });
    }
  </script>
</body>
</html>
"""

class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/ask":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = payload.get("question", "")
            res = RAG.answer(question)
            if res.answered:
                final_answer, provider = generate_polished_response(
                    system_prompt="You are a financial compliance assistant. Rewrite the verified facts into a clear 2-3 sentence executive answer. Preserve every number and [source#cN] citation exactly. Never add outside facts.",
                    user_prompt=f"Question: {question}\nVerified Facts: {res.answer}\nAllowed Citations: {res.citations}",
                    fallback_text=res.answer,
                )
            else:
                final_answer, provider = res.answer, "Refusal Gate (Zero LLM Guessing)"

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({
                "answered": res.answered,
                "answer": final_answer,
                "citations": res.citations,
                "provider": provider,
            }).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8001), AppHandler)
    print("Financial RAG Web App running at http://127.0.0.1:8001")
    server.serve_forever()