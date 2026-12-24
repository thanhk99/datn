#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DATN-AI Web Chat Server (Mạng Nội bộ LAN & Web Browser)
======================================================
Hỗ trợ đồng nghiệp trong cùng mạng nội bộ (Wi-Fi/LAN) truy cập qua trình duyệt:
1. Giao diện Chat trực quan (hỗ trợ hiển thị đầy đủ Markdown, Tables BCTC, Code, v.v.)
2. Quản lý Session riêng cho từng người dùng trong mạng LAN
3. Kết nối trực tiếp với AgentOrchestrator (Kev-9B System 1 + Prompt mới nhất + MCP Tools)
"""

import os
import sys
import time
import socket
import uuid
from typing import Dict, List, Any, Optional
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Khởi tạo Agent Orchestrator
from agents.orchestrator import AgentOrchestrator

print("⚡ Đang khởi tạo DATN-AI Agent Orchestrator...", flush=True)
orchestrator = AgentOrchestrator()
print(f"✅ DATN-AI Agent Orchestrator sẵn sàng! (USE_KEV={orchestrator.use_kev})", flush=True)

app = FastAPI(title="DATN-AI Internal Chat UI")

# Quản lý lịch sử chat theo session của từng người dùng
sessions: Dict[str, List[Dict[str, str]]] = {}


def get_local_ips() -> List[str]:
    """Lấy danh sách địa chỉ IP nội bộ của máy chủ."""
    ips = []
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.append(ip)
    except Exception:
        pass
    if not ips:
        ips = ["127.0.0.1"]
    return ips


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


@app.get("/api/info")
def get_info():
    return {
        "status": "online",
        "use_kev": orchestrator.use_kev,
        "local_ips": get_local_ips()
    }


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    query = req.query.strip()
    if not query:
        return JSONResponse(status_code=400, content={"error": "Nội dung câu hỏi trống."})

    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]
    t0 = time.perf_counter()

    try:
        response = orchestrator.handle_request(query, history)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        # Lưu lịch sử chat
        history.append({"user": query, "agent": response})
        if len(history) > 10:
            history.pop(0)

        return {
            "session_id": session_id,
            "response": response,
            "latency_ms": latency_ms
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return JSONResponse(status_code=500, content={
            "session_id": session_id,
            "error": f"Lỗi hệ thống: {str(e)}",
            "latency_ms": latency_ms
        })


@app.post("/api/clear")
def clear_session(req: Dict[str, str]):
    session_id = req.get("session_id")
    if session_id and session_id in sessions:
        sessions[session_id] = []
    return {"status": "cleared"}


@app.get("/", response_class=HTMLResponse)
def index_page():
    local_ips = get_local_ips()
    ips_str = " | ".join([f"http://{ip}:8501" for ip in local_ips])

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DATN-AI</title>
  
  <!-- Nạp thư viện Marked.js để render chuẩn Markdown & Tables -->
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  
  <style>
    :root {{
      --bg-color: #0f172a;
      --panel-bg: #1e293b;
      --border-color: #334155;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --vix-red: #ef4444;
      --vix-red-hover: #dc2626;
      --bot-msg-bg: #1e293b;
      --user-msg-bg: #2563eb;
      --accent-cyan: #38bdf8;
      --accent-green: #4ade80;
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: var(--bg-color);
      color: var(--text-main);
      height: 100vh;
      display: flex;
      flex-direction: column;
    }}

    header {{
      background: var(--panel-bg);
      border-bottom: 1px solid var(--border-color);
      padding: 12px 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-shrink: 0;
    }}

    .logo-container {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .logo-badge {{
      background: linear-gradient(135deg, #ef4444, #b91c1c);
      color: white;
      font-weight: 800;
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 16px;
      letter-spacing: 0.5px;
    }}

    .title-group h1 {{
      font-size: 16px;
      font-weight: 700;
      color: var(--text-main);
    }}

    .title-group p {{
      font-size: 12px;
      color: var(--text-muted);
    }}

    .header-right {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .lan-info {{
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.3);
      color: var(--accent-cyan);
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
    }}

    .clear-btn {{
      background: transparent;
      border: 1px solid var(--border-color);
      color: var(--text-muted);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
      transition: all 0.2s;
    }}
    .clear-btn:hover {{
      background: #334155;
      color: var(--text-main);
    }}

    /* Main Chat Container */
    #chat-box {{
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}

    .msg-row {{
      display: flex;
      gap: 12px;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
    }}

    .msg-row.user {{
      justify-content: flex-end;
    }}

    .avatar {{
      width: 36px;
      height: 36px;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 13px;
      flex-shrink: 0;
    }}

    .avatar.bot {{
      background: #ef4444;
      color: white;
    }}

    .avatar.user {{
      background: #2563eb;
      color: white;
    }}

    .bubble {{
      padding: 14px 18px;
      border-radius: 12px;
      font-size: 14px;
      line-height: 1.6;
      word-break: break-word;
      max-width: 85%;
    }}

    .msg-row.user .bubble {{
      background: var(--user-msg-bg);
      color: white;
      border-bottom-right-radius: 2px;
    }}

    .msg-row.bot .bubble {{
      background: var(--bot-msg-bg);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      border-bottom-left-radius: 2px;
    }}

    /* Markdown Styling */
    .bubble h1, .bubble h2, .bubble h3, .bubble h4 {{
      margin: 14px 0 8px 0;
      color: #38bdf8;
      font-weight: 700;
    }}
    .bubble h1 {{ font-size: 18px; }}
    .bubble h2 {{ font-size: 16px; border-bottom: 1px solid #334155; padding-bottom: 4px; }}
    .bubble h3 {{ font-size: 15px; }}

    .bubble p {{
      margin-bottom: 8px;
    }}
    .bubble p:last-child {{
      margin-bottom: 0;
    }}

    .bubble ul, .bubble ol {{
      margin: 8px 0 8px 24px;
    }}
    .bubble li {{
      margin-bottom: 4px;
    }}

    /* Markdown Table Rendering */
    .bubble table {{
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0;
      font-size: 13px;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border-color);
    }}

    .bubble th, .bubble td {{
      padding: 8px 12px;
      border: 1px solid var(--border-color);
      text-align: left;
    }}

    .bubble th {{
      background-color: #0f172a;
      color: #38bdf8;
      font-weight: 600;
    }}

    .bubble tr:nth-child(even) {{
      background-color: rgba(255, 255, 255, 0.02);
    }}

    .bubble tr:hover {{
      background-color: rgba(56, 189, 248, 0.05);
    }}

    .bubble em.down {{
      color: #f87171;
      font-weight: 700;
      font-style: normal;
    }}

    .bubble em.up {{
      color: #4ade80;
      font-weight: 700;
      font-style: normal;
    }}

    .bubble code {{
      background: #0f172a;
      padding: 2px 6px;
      border-radius: 4px;
      font-family: Consolas, Monaco, "Courier New", monospace;
      font-size: 12px;
      color: #f59e0b;
    }}

    .bubble pre {{
      background: #0f172a;
      padding: 12px;
      border-radius: 8px;
      overflow-x: auto;
      margin: 10px 0;
      border: 1px solid var(--border-color);
    }}

    .bubble pre code {{
      background: transparent;
      padding: 0;
      color: var(--text-main);
    }}

    .meta-tag {{
      margin-top: 8px;
      font-size: 11px;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    /* Suggestion Chips */
    .chips-container {{
      max-width: 900px;
      width: 100%;
      margin: 0 auto 10px auto;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 0 20px;
    }}

    .chip {{
      background: #1e293b;
      border: 1px solid var(--border-color);
      color: var(--text-muted);
      padding: 6px 12px;
      border-radius: 20px;
      font-size: 12px;
      cursor: pointer;
      transition: all 0.2s;
    }}
    .chip:hover {{
      background: #334155;
      color: #38bdf8;
      border-color: #38bdf8;
    }}

    /* Input Footer */
    footer {{
      background: var(--panel-bg);
      border-top: 1px solid var(--border-color);
      padding: 16px 20px;
      flex-shrink: 0;
    }}

    .input-container {{
      max-width: 900px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
    }}

    #query-input {{
      flex: 1;
      background: #0f172a;
      border: 1px solid var(--border-color);
      border-radius: 10px;
      padding: 12px 16px;
      color: var(--text-main);
      font-size: 14px;
      outline: none;
      transition: border-color 0.2s;
    }}

    #query-input:focus {{
      border-color: #38bdf8;
    }}

    #send-btn {{
      background: var(--vix-red);
      color: white;
      border: none;
      border-radius: 10px;
      padding: 0 24px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: background 0.2s;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    #send-btn:hover {{
      background: var(--vix-red-hover);
    }}

    #send-btn:disabled {{
      background: #475569;
      cursor: not-allowed;
    }}

    /* Loading dots */
    .typing-indicator span {{
      height: 8px;
      width: 8px;
      background-color: var(--text-muted);
      display: inline-block;
      border-radius: 50%;
      animation: bounce 1.4s infinite ease-in-out both;
      margin: 0 2px;
    }}
    .typing-indicator span:nth-child(1) {{ animation-delay: -0.32s; }}
    .typing-indicator span:nth-child(2) {{ animation-delay: -0.16s; }}
    @keyframes bounce {{
      0%, 80%, 100% {{ transform: scale(0); }}
      40% {{ transform: scale(1.0); }}
    }}
  </style>
</head>
<body>

  <div id="chat-box">
    <div class="msg-row bot">
      <div class="avatar bot">DATN</div>
      <div class="bubble">
        <p>Xin chào! Tôi là trợ lý ảo <strong>DATN-AI</strong>. Tôi có thể hỗ trợ bạn tra cứu giá cổ phiếu, phân tích kỹ thuật, báo cáo tài chính doanh nghiệp, tin tức thị trường và giải đáp các quy định giao dịch chứng khoán.</p>
      </div>
    </div>
  </div>

  <div class="chips-container">
    <div class="chip" onclick="quickAsk('Giá cổ phiếu VIX hôm nay bao nhiêu?')">📈 Giá cổ phiếu VIX</div>
    <div class="chip" onclick="quickAsk('Báo cáo tài chính VNM 2024 quý 4')">📊 BCTC VNM 2024</div>
    <div class="chip" onclick="quickAsk('Giá vàng thế giới hôm nay')">🌍 Giá vàng thế giới</div>
    <div class="chip" onclick="quickAsk('Tỷ lệ vay Margin tại VIX')">💳 Tỷ lệ vay Margin</div>
    <div class="chip" onclick="quickAsk('App tôi bị giật liên tục phải làm sao?')">📱 Sự cố App VIX</div>
    <div class="chip" onclick="quickAsk('Chỉ báo RSI của VHM hiện tại là bao nhiêu?')">📐 Chỉ báo kỹ thuật</div>
  </div>

  <footer>
    <div class="input-container">
      <input type="text" id="query-input" placeholder="Nhập câu hỏi chứng khoán, dịch vụ VIX, giá vàng, BCTC..." autocomplete="off">
      <button id="send-btn" onclick="handleSend()">
        <span>Gửi</span>
      </button>
    </div>
  </footer>

  <script>
    const chatBox = document.getElementById('chat-box');
    const queryInput = document.getElementById('query-input');
    const sendBtn = document.getElementById('send-btn');
    let sessionId = localStorage.getItem('vix_chat_session_id');
    if (!sessionId) {{
      sessionId = 'vix_' + Math.random().toString(36).substring(2, 10);
      localStorage.setItem('vix_chat_session_id', sessionId);
    }}

    // Fallback markdown parser nếu marked.js không tải được từ CDN
    function renderMarkdown(rawText) {{
      if (window.marked && typeof window.marked.parse === 'function') {{
        try {{
          // Cấu hình marked parse tables và break line
          window.marked.setOptions({{ breaks: true, gfm: true }});
          return window.marked.parse(rawText);
        }} catch(e) {{
          console.warn('Marked parse error, using fallback:', e);
        }}
      }}

      // Fallback regex renderer nếu mất kết nối internet
      let html = rawText
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');

      // Tables
      html = html.replace(/\|(.+)\|/g, function(match) {{
        const cells = match.split('|').filter(c => c.trim().length > 0);
        return '<tr>' + cells.map(c => '<td>' + c.trim() + '</td>').join('') + '</tr>';
      }});
      html = html.replace(/(<tr>.+<\\/tr>\\s*)+/g, '<table border="1">$&</table>');

      // Bold & Italic
      html = html.replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>');
      html = html.replace(/\\*(.*?)\\*/g, '<em>$1</em>');
      html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
      html = html.replace(/\\n/g, '<br>');
      return html;
    }}

    function scrollToBottom() {{
      chatBox.scrollTop = chatBox.scrollHeight;
    }}

    function quickAsk(text) {{
      queryInput.value = text;
      handleSend();
    }}

    async function handleSend() {{
      const text = queryInput.value.trim();
      if (!text) return;

      queryInput.value = '';
      sendBtn.disabled = true;

      // 1. Thêm User Message
      const userRow = document.createElement('div');
      userRow.className = 'msg-row user';
      userRow.innerHTML = `
        <div class="bubble">${{text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')}}</div>
        <div class="avatar user">Bạn</div>
      `;
      chatBox.appendChild(userRow);
      scrollToBottom();

      // 2. Thêm Bot Loading Message
      const botRow = document.createElement('div');
      botRow.className = 'msg-row bot';
      botRow.innerHTML = `
        <div class="avatar bot">DATN</div>
        <div class="bubble">
          <div class="typing-indicator">
            <span></span><span></span><span></span>
          </div>
        </div>
      `;
      chatBox.appendChild(botRow);
      scrollToBottom();

      try {{
        const resp = await fetch('/api/chat', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ query: text, session_id: sessionId }})
        }});

        const data = await resp.json();
        const bubble = botRow.querySelector('.bubble');

        if (resp.ok) {{
          bubble.innerHTML = renderMarkdown(data.response);
          const metaDiv = document.createElement('div');
          metaDiv.className = 'meta-tag';
          metaDiv.innerHTML = `⏱️ Phản hồi trong ${{data.latency_ms}} ms`;
          bubble.appendChild(metaDiv);
        }} else {{
          bubble.innerHTML = `<span style="color:#f87171;">⚠️ ${{data.error || 'Có lỗi xảy ra khi xử lý yêu cầu.'}}</span>`;
        }}
      }} catch (err) {{
        const bubble = botRow.querySelector('.bubble');
        bubble.innerHTML = `<span style="color:#f87171;">❌ Không thể kết nối tới server: ${{err.message}}</span>`;
      }} finally {{
        sendBtn.disabled = false;
        queryInput.focus();
        scrollToBottom();
      }}
    }}

    async function clearChat() {{
      if (confirm('Bạn có chắc muốn xóa toàn bộ đoạn hội thoại?')) {{
        await fetch('/api/clear', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ session_id: sessionId }})
        }});
        chatBox.innerHTML = `
          <div class="msg-row bot">
            <div class="avatar bot">DATN</div>
            <div class="bubble">
              <p>Đoạn chat đã được đặt lại. Bạn có thể hỏi câu hỏi mới!</p>
            </div>
          </div>
        `;
        scrollToBottom();
      }}
    }}

    queryInput.addEventListener('keydown', (e) => {{
      if (e.key === 'Enter') {{
        handleSend();
      }}
    }});

    queryInput.focus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    local_ips = get_local_ips()
    port = 8501

    print("\n" + "=" * 80)
    print("🌐 DATN-AI WEB CHAT SERVER ĐANG CHẠY TRÊN MẠNG NỘI BỘ (LAN):")
    print("=" * 80)
    print("👉 Bạn có thể truy cập trên máy này:")
    print(f"   http://localhost:{port}")
    print(f"   http://127.0.0.1:{port}")
    print("\n👉 Đồng nghiệp trong mạng nội bộ (Wi-Fi/LAN) có thể mở trình duyệt vào:")
    for ip in local_ips:
        print(f"   http://{ip}:{port}")
    print("=" * 80 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
