# DATN-AI — Hệ Thống Trợ Lý Đa Tác Tử Tài Chính (Multi-Agent + System 1 + MCP)

Hệ thống trợ lý ảo phân tích chứng khoán & tài chính theo kiến trúc **Nhận thức Kép (Dual-Process)**:
- **System 1 (Local GPU — `Qwen3.5:9B` LoRA 16-bit):** Thực hiện kiểm duyệt an toàn (`SafeGuard`), phân loại định tuyến (`Router` 8 Agents) và lọc công cụ đa tầng (`Multi-Candidate Tool & Symbol Selector`) trong `< 400 ms`.
- **System 2 (Cloud LLM + MCP + Qdrant RAG):** Tổng hợp phân tích, truy vấn dữ liệu thật từ **Oracle DB** và tài liệu **Qdrant** qua chuẩn **Model Context Protocol (MCP)**, hỗ trợ **Fast-Path 1-Shot** và **ReAct Self-Healing**.
- **Observability:** Tích hợp **Langfuse** đo chi tiết latency & token usage theo từng Agent/Span (tự động bỏ qua an toàn nếu Langfuse chưa bật).

---

## 1. Cấu trúc thư mục

```text
kg_demo/
├── agents/                  # Orchestrator, BaseAgent (ReAct + Fast-Path), 8 Agents & PromptManager
│   └── prompts/             # Đặt các file system prompt (*.txt) tại đây (xem agents/prompts/README.md)
├── data_layer/              # CloudLLMClient, KevClient (System 1), KevToolSelector, DataAggregator
├── mcp/                     # MCP Client Manager, JSON-RPC 2.0 stdio, 7 MCP Servers & Tool Schemas
├── data_collector/          # Crawler (vixs.vn), Web Search (SerpAPI/Tavily/DDG) & RAG Vector Store
├── observability/           # Langfuse tracing decorators (@observe_span, @observe_generation)
├── report/                  # Báo cáo đối chuẩn, ảnh tổng kết & file CSV bằng chứng Langfuse
├── web_chat_server.py       # Web Chat UI (FastAPI + Markdown/Tables, hỗ trợ mạng nội bộ LAN)
├── agent_bot.py             # Giao diện dòng lệnh (CLI Bot)
├── .env.example             # Mẫu cấu hình biến môi trường
└── requirements.txt         # Danh sách thư viện Python
```

---

## 2. Yêu cầu & Cài đặt

- **Python:** 3.10 trở lên
- Cài đặt các gói phụ thuộc:

```bash
pip install -r requirements.txt
```

---

## 3. Cấu hình trước khi chạy

### Bước 1: Tạo file `.env`
Sao chép từ `.env.example` và điền thông tin kết nối của bạn:

```powershell
Copy-Item .env.example .env
```

Các biến chính trong `.env`:
- **Cloud LLM (bắt buộc):** `CLOUD_MODEL_NAME`, `CLOUD_MODEL_URL`, `CLOUD_API_KEY`
- **System 1 Kev-9B (tuỳ chọn):** `USE_KEV=true`, `USE_KEV_TOOL_SELECTOR=true`, `KEV_SERVER_URL=http://<server-ip>:8000`
- **Dữ liệu MCP:** `DATABASE_URL` (Oracle DB), `QDRANT_URL` (Qdrant Vector DB), `MCP_PREWARM=true`
- **Langfuse (tuỳ chọn):** `LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`

### Bước 2: Chuẩn bị System Prompts
Đặt các file prompt `.txt` cho 8 Agent vào thư mục `agents/prompts/` (xem danh sách đầy đủ trong [`agents/prompts/README.md`](agents/prompts/README.md)).

---

## 4. Hướng dẫn chạy hệ thống

### Cách A: Chạy chế độ Hybrid (`Kev-9B System 1 + Cloud LLM`) — Khuyến nghị

**1. Khởi động Web Chat UI (`http://localhost:8501`):**
```powershell
$env:USE_KEV="true"
$env:USE_KEV_TOOL_SELECTOR="true"
python -u -X utf8 web_chat_server.py
```
> Sau khi khởi động, mở trình duyệt tại `http://localhost:8501` (hoặc truy cập qua IP mạng LAN hiển thị trên terminal).

**2. Hoặc chạy CLI Bot trên terminal:**
```powershell
$env:USE_KEV="true"
$env:USE_KEV_TOOL_SELECTOR="true"
python -u -X utf8 agent_bot.py
```

---

### Cách B: Chạy chế độ Full Cloud LLM (không cần Kev-9B Server)

**Web Chat UI:**
```powershell
$env:USE_KEV="false"
$env:USE_KEV_TOOL_SELECTOR="false"
python -u -X utf8 web_chat_server.py
```

**CLI Bot:**
```powershell
$env:USE_KEV="false"
$env:USE_KEV_TOOL_SELECTOR="false"
python -u -X utf8 agent_bot.py
```

> Khi khởi động thành công, log terminal sẽ xác nhận rõ chế độ đang chạy:
> - `USE_KEV=True` → Chế độ **Hybrid (Kev-9B + Cloud LLM)**
> - `USE_KEV=False` → Chế độ **Full Cloud LLM**

---

## 5. Kết quả đối chuẩn thực nghiệm

Chi tiết xem tại [`report/bao_cao_so_sanh_full_llm_vs_kev_llm.md`](report/bao_cao_so_sanh_full_llm_vs_kev_llm.md) và [`report/langfuse_agent_timing_evidence.csv`](report/langfuse_agent_timing_evidence.csv):

| Tiêu chí (Đo thực tế trên Oracle DB + Qdrant + Langfuse) | Full Cloud LLM | Kev-9B + Cloud LLM | Mức cải thiện |
|---|---:|---:|---:|
| Thời gian phản hồi TB (10 câu hỏi thực tế) | `41.56 s` | **`19.87 s`** | **Nhanh hơn `2.09x` (-52.2%)** |
| Thời gian tầng System 1 (`SafeGuard + Router`) | `14,222 ms` | **`396 ms`** | **Nhanh hơn `35.9x`** |
| Chặn câu hỏi vi phạm (`SafeGuard Block`) | `11,619 ms` | **`169 ms`** | **Nhanh hơn `68.75x`** |
| Chi phí Cloud Tokens TB / câu (6 nhóm Agent) | `26,100 tokens` | **`9,522 tokens`** | **Tiết kiệm `63.5%` token** |
