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
  <title>Apex Treasury & Financial Filings Intelligence</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --navy: #0f2942;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --green: #047857;
      --green-bg: #ecfdf5;
      --amber: #b45309;
      --amber-bg: #fffbeb;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      -webkit-font-smoothing: antialiased;
    }
    .topbar {
      background: var(--navy);
      color: #ffffff;
      padding: 14px 32px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid #1e3a5f;
    }
    .brand { display: flex; align-items: center; gap: 12px; font-weight: 600; font-size: 16px; letter-spacing: -0.01em; }
    .brand-mark {
      width: 28px; height: 28px; border-radius: 6px; background: #2563eb;
      display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: 14px;
    }
    .env-pill {
      font-size: 12px; background: rgba(255,255,255,0.12); color: #e2e8f0;
      padding: 5px 12px; border-radius: 999px; font-weight: 500;
    }
    .main { max-width: 1040px; margin: 28px auto; padding: 0 20px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px; }
    .kpi-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px;
    }
    .kpi-label { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
    .kpi-value { font-size: 22px; font-weight: 700; color: var(--text); margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 12px; color: var(--green); margin-top: 4px; font-weight: 500; }
    .workspace { display: grid; grid-template-columns: 280px 1fr; gap: 20px; align-items: start; }
    @media (max-width: 820px) { .workspace { grid-template-columns: 1fr; } }
    .sidebar {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 18px;
    }
    .sidebar h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 0 0 12px; }
    .doc-item {
      padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 13px;
    }
    .doc-item:last-child { border-bottom: none; padding-bottom: 0; }
    .doc-title { font-weight: 600; color: var(--text); display: block; }
    .doc-meta { font-size: 11px; color: var(--muted); margin-top: 2px; display: block; }
    .panel {
      background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 24px;
    }
    .panel-title { font-size: 18px; font-weight: 600; margin: 0 0 6px; }
    .panel-desc { font-size: 14px; color: var(--muted); margin: 0 0 18px; line-height: 1.5; }
    .search-bar { display: flex; gap: 10px; margin-bottom: 14px; }
    input[type="text"] {
      flex: 1; padding: 12px 14px; font-size: 14px; border: 1px solid #cbd5e1;
      border-radius: 8px; color: var(--text); outline: none; transition: border-color 0.15s;
    }
    input[type="text"]:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(29,78,216,0.1); }
    button.btn-primary {
      background: var(--accent); color: #ffffff; border: none; padding: 0 20px;
      font-size: 14px; font-weight: 600; border-radius: 8px; cursor: pointer;
    }
    button.btn-primary:hover { background: #1e40af; }
    .quick-queries { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
    .chip {
      background: #f1f5f9; border: 1px solid var(--border); color: #334155;
      font-size: 12px; font-weight: 500; padding: 6px 11px; border-radius: 6px; cursor: pointer;
    }
    .chip:hover { background: #e2e8f0; color: var(--text); }
    .response-card {
      border: 1px solid var(--border); border-radius: 8px; padding: 20px; background: #fcfcfd; display: none;
    }
    .status-pill {
      display: inline-block; font-size: 11px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.04em; padding: 4px 10px; border-radius: 999px; margin-bottom: 12px;
    }
    .status-verified { background: var(--green-bg); color: var(--green); }
    .status-unverified { background: var(--amber-bg); color: var(--amber); }
    .answer-body { font-size: 15px; line-height: 1.68; color: var(--text); margin-bottom: 16px; }
    .sources-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 8px; }
    .source-list { display: flex; flex-wrap: wrap; gap: 8px; }
    .source-badge {
      background: var(--accent-soft); color: var(--accent); border: 1px solid #bfdbfe;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      padding: 4px 10px; border-radius: 6px; font-weight: 500;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark">A</span>
      <span>Apex Financial & Treasury Intelligence</span>
    </div>
    <span class="env-pill">FY2026 Q3 • Verified Filing Repository</span>
  </header>

  <main class="main">
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Q3 2026 Revenue</div>
        <div class="kpi-value">$412.7M</div>
        <div class="kpi-sub">15.0% Operating Margin</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Revolver Availability</div>
        <div class="kpi-value">$185.0M</div>
        <div class="kpi-sub">$250.0M Total Facility</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Net Leverage Ratio</div>
        <div class="kpi-value">1.15x</div>
        <div class="kpi-sub">Covenant Max: 2.75x</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Firm Backlog</div>
        <div class="kpi-value">$712.0M</div>
        <div class="kpi-sub">1.08x Book-to-Bill</div>
      </div>
    </section>

    <div class="workspace">
      <aside class="sidebar">
        <h2>Indexed Filings & Policies</h2>
        <div class="doc-item">
          <span class="doc-title">Q3 2026 Financial Highlights</span>
          <span class="doc-meta">apex_q3_2026_summary.txt</span>
        </div>
        <div class="doc-item">
          <span class="doc-title">FY2026 Guidance & Segments</span>
          <span class="doc-meta">fy2026_guidance_and_segments.txt</span>
        </div>
        <div class="doc-item">
          <span class="doc-title">Revolving Credit Covenants</span>
          <span class="doc-meta">credit_facility_covenants.md</span>
        </div>
        <div class="doc-item">
          <span class="doc-title">Corporate Treasury Policy</span>
          <span class="doc-meta">apex_treasury_policy.md</span>
        </div>
        <div class="doc-item">
          <span class="doc-title">FX & Rate Hedging Policy</span>
          <span class="doc-meta">fx_hedging_policy.md</span>
        </div>
      </aside>

      <section class="panel">
        <h1 class="panel-title">Document Research & Policy Verification</h1>
        <p class="panel-desc">Query audited financial releases, debt covenants, and corporate treasury controls. Every response is strictly verified against indexed source passages.</p>

        <div class="search-bar">
          <input type="text" id="questionInput" placeholder="Enter a financial, covenant, or treasury policy question..." onkeydown="if(event.key==='Enter') submitQuestion()" />
          <button class="btn-primary" onclick="submitQuestion()">Search</button>
        </div>

        <div class="quick-queries">
          <button class="chip" onclick="askPreset('What is the maximum consolidated net leverage ratio allowed under the revolving credit facility?')">Net Leverage Covenant</button>
          <button class="chip" onclick="askPreset('When does a capital expenditure project require Audit & Risk Committee approval?')">Capex Approval Threshold</button>
          <button class="chip" onclick="askPreset('What hedge coverage band applies to committed forecasted FX cash flows for 0 to 6 months?')">FX Hedge Coverage (0–6M)</button>
          <button class="chip" onclick="askPreset('What was Precision Automation Systems quarterly revenue and segment operating margin?')">Automation Segment Margin</button>
          <button class="chip" onclick="askPreset('What dividend per share was declared for Q4 2027?')">Q4 2027 Dividend Check</button>
        </div>

        <div class="response-card" id="resultBox">
          <span class="status-pill" id="statusLabel"></span>
          <div class="answer-body" id="answerText"></div>
          <div id="sourcesSection">
            <div class="sources-label">Referenced Source Passages</div>
            <div class="source-list" id="citationsRow"></div>
          </div>
        </div>
      </section>
    </div>
  </main>

  <script>
    function askPreset(q) {
      document.getElementById('questionInput').value = q;
      submitQuestion();
    }

    async function submitQuestion() {
      const q = document.getElementById('questionInput').value.trim();
      if (!q) return;
      const box = document.getElementById('resultBox');
      const statusEl = document.getElementById('statusLabel');
      const answerEl = document.getElementById('answerText');
      const sourcesSec = document.getElementById('sourcesSection');
      const citationsRow = document.getElementById('citationsRow');

      box.style.display = 'block';
      statusEl.className = 'status-pill';
      statusEl.textContent = 'Reviewing Filings...';
      answerEl.textContent = '';
      sourcesSec.style.display = 'none';
      citationsRow.innerHTML = '';

      const resp = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });
      const data = await resp.json();

      if (data.answered) {
        statusEl.className = 'status-pill status-verified';
        statusEl.textContent = 'Verified Source Match';
      } else {
        statusEl.className = 'status-pill status-unverified';
        statusEl.textContent = 'Not Found in Indexed Filings';
      }

      answerEl.textContent = data.answer;
      if (data.citations && data.citations.length > 0) {
        sourcesSec.style.display = 'block';
        data.citations.forEach(c => {
          const badge = document.createElement('span');
          badge.className = 'source-badge';
          badge.textContent = c;
          citationsRow.appendChild(badge);
        });
      }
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
                final_answer, _ = generate_polished_response(
                    system_prompt="You are a senior corporate financial analyst. Write a clear, concise 2-3 sentence executive response using only the verified facts provided. Preserve all figures and [source#cN] citations accurately without mentioning AI or system internals.",
                    user_prompt=f"Question: {question}\nVerified Facts: {res.answer}\nCitations: {res.citations}",
                    fallback_text=res.answer,
                )
            else:
                final_answer = "The requested information is not disclosed in the currently indexed financial filings or treasury policy documents."

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({
                "answered": res.answered,
                "answer": final_answer,
                "citations": res.citations,
            }).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8001), AppHandler)
    print("Apex Treasury & Filings Portal running at http://127.0.0.1:8001")
    server.serve_forever()