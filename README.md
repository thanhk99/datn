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
├── training/                # Pipeline chưng cất dữ liệu, huấn luyện LoRA 16-bit, đánh giá & serve System 1 (Qwen3.5:9B)
├── observability/           # Langfuse tracing decorators (@observe_span, @observe_generation)
├── report/                  # Báo cáo đối chuẩn, ảnh tổng kết & file CSV bằng chứng Langfuse
├── web_chat_server.py       # Web Chat UI (FastAPI + Markdown/Tables, hỗ trợ mạng nội bộ LAN)
├── agent_bot.py             # Giao diện dòng lệnh (CLI Bot)
├── .env.example             # Mẫu cấu hình biến môi trường
└── requirements.txt         # Danh sách thư viện Python
```

### Chi tiết các file trong thư mục `agents/`

| File / Thư mục | Vai trò chính |
|---|---|
| [`orchestrator.py`](agents/orchestrator.py) | **Bộ điều phối trung tâm (`AgentOrchestrator`):** Điểm vào của mọi câu hỏi. Tự động chọn luồng **Hybrid** (`USE_KEV=true` — gọi `KevClient` 1 request duy nhất cho cả SafeGuard + Routing) hoặc **Full LLM** (`USE_KEV=false` — gọi lần lượt `SafeGuardAgent` → `RouterAgent`), chặn yêu cầu vi phạm, khởi tạo Agent chuyên trách và gọi `flush_observations()` cho Langfuse. |
| [`safeguard_agent.py`](agents/safeguard_agent.py) | **Tác tử kiểm duyệt an toàn (`SafeGuardAgent`):** Kiểm tra câu hỏi có vi phạm chính sách bảo mật/nội dung không và trả về `allow` hoặc `not_allow` (dùng khi chạy chế độ Full LLM hoặc gọi trực tiếp với `KevClient`). |
| [`router_agent.py`](agents/router_agent.py) | **Tác tử định tuyến (`RouterAgent`):** Phân loại câu hỏi người dùng vào đúng 1 trong 8 nhóm chuyên trách (`price_related`, `company_related`, `market_related`, `indicator_related`, `news_related`, `trading_related`, `vix_related`, `general`). |
| [`agent_factory.py`](agents/agent_factory.py) | **Nhà máy khởi tạo Agent (`create_agent`):** Ánh xạ tên nhóm từ Router sang `BaseAgent` tương ứng, nạp đúng system prompt qua `PromptManager` và cấu hình từ `AGENT_CONFIGS` (tự động fallback về `GeneralAgent` nếu nhãn không hợp lệ). |
| [`base_agent.py`](agents/base_agent.py) | **Lõi thực thi Agent (`BaseAgent`):** Chạy toàn bộ vòng đời truy xuất & trả lời của 8 Agent chuyên trách — gồm cắt ngữ cảnh `memory`, tiền chọn công cụ qua `KevToolSelector` (Multi-Candidate + Tool Suite), **Fast-Path 1-Shot MCP** (bỏ qua vòng LLM lượt 1 khi Kev-9B tự tin ≥ 85%), vòng lặp **ReAct** tối đa 3 lượt kèm cơ chế **ReAct Self-Healing** tự phục hồi danh sách tool nếu tool trả về rỗng/lỗi. |
| [`agent_config.py`](agents/agent_config.py) | **Cấu hình tập trung (`AGENT_CONFIGS`):** Khai báo Cloud model (`CLOUD_MODEL_NAME`), `temperature`, `max_tokens`, `memory`, `max_iterations` và danh sách nhóm **MCP Server** (`Price`, `TA MCP`, `Company`, `FS MCP`, `Market MCP`, `News`, `VIX MCP`) được cấp quyền cho từng Agent. |
| [`prompt_manager.py`](agents/prompt_manager.py) | **Quản lý System Prompt (`PromptManager`):** Đọc và cache các file `.txt` từ `agents/prompts/`, đồng thời tự động chèn thời gian thực (`{{CURRENT_DATETIME}}`) vào prompt trước khi gửi cho LLM. |
| [`prompts/`](agents/prompts/README.md) | **Thư mục chứa System Prompts (`*.txt`):** Chứa prompt riêng cho từng Agent (được loại trừ khỏi Git vì lý do bảo mật nghiệp vụ; xem hướng dẫn cấu trúc tại [`agents/prompts/README.md`](agents/prompts/README.md)). |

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

### Cách A: Chạy chế độ Hybrid (`Kev-9B System 1 + Cloud LLM`)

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

## 5. Hướng dẫn chạy Crawl Data & Embedding (RAG Tài liệu)

Module thu thập dữ liệu & embedding nằm trong thư mục `data_collector/` và file điều phối `pipeline_data.py`:

### 5.1. Crawl 1 trang tài liệu cụ thể (ví dụ hướng dẫn chứng khoán)
```powershell
python -u -X utf8 -c "from data_collector.document_processor import extract_content; res = extract_content('https://vixs.vn/ho-tro/quy-dinh-giao-dich-hsx'); print(res['status'], res['title'], len(res['text']))"
```

### 5.2. Chạy trọn gói Pipeline: Tìm kiếm → Crawl → Chunk & Embedding → Vector Search
Cấu hình endpoint embedding trong `.env` (ví dụ `EMBEDDING_BASE_URL=http://<ollama-gpu-host>:11434` và `EMBEDDING_MODEL=bge-m3:latest`), sau đó chạy:

```powershell
python -u -X utf8 pipeline_data.py
```

Quy trình tự động thực hiện 3 giai đoạn:
1. **Crawl & Trích xuất:** Tìm kiếm qua DuckDuckGo / Tavily / SerpAPI và tách văn bản sạch kèm bảng Markdown (`trafilatura` + `BeautifulSoup`).
2. **Chunk & Embedding:** Chia nhỏ văn bản (`chunk_size=800`, `overlap=100`), tạo vector qua `data_collector/vector_store.py` và lưu chỉ mục vào ChromaDB / Qdrant.
3. **Truy xuất RAG:** Tìm Top-K đoạn văn bản tương đồng nhất để đưa vào ngữ cảnh LLM.

---

## 6. Hướng dẫn Chưng cất dữ liệu, Train & Serve Mô hình System 1 (GPU Server)

Mã nguồn chưng cất dữ liệu, huấn luyện, đánh giá và phục vụ mô hình System 1 (`Qwen3.5:9B` LoRA 16-bit) được đặt trong thư mục [`training/`](training/README.md) (tối ưu cho GPU NVIDIA L40 Offline / Air-gapped; dữ liệu `.jsonl` và trọng số/checkpoints được loại trừ khỏi Git).

- [`training/export_langfuse_dataset.py`](training/export_langfuse_dataset.py): Trích xuất traces từ Langfuse thành dữ liệu huấn luyện thô.
- [`training/distill_v3_dataset.py`](training/distill_v3_dataset.py): Chưng cất tri thức (Distillation) đa nhiệm `SafeGuard + Router + Tool Selector + Rationale`.
- [`training/train_kev_9b.py`](training/train_kev_9b.py): Huấn luyện Supervised Fine-Tuning (LoRA 16-bit `bfloat16`, không lượng tử hóa).
- [`training/evaluate_kev.py`](training/evaluate_kev.py) & [`training/evaluate_val_set.py`](training/evaluate_val_set.py): Đánh giá độ chính xác từng tác vụ trên tập validation.
- [`training/serve_kev.py`](training/serve_kev.py): FastAPI Serving Engine cho System 1 (`POST /v1/predict`).

### Bước 1: Xuất & Chưng cất dữ liệu từ Langfuse Traces
```bash
python3 training/export_langfuse_dataset.py
python3 training/distill_v3_dataset.py
```

### Bước 2: Huấn luyện Supervised Fine-Tuning (LoRA 16-bit `bfloat16`) trên GPU Server
Chạy ngầm (`-d`) trong container Docker trên GPU Server để tránh ngắt kết nối SSH:

```bash
docker exec -d vix-dual-9b bash -c "python3 training/train_kev_9b.py \
  --init_from weights/Qwen3.5-9B-Base \
  --train_data training/data/train_v3.jsonl \
  --val_data training/data/val_v3.jsonl \
  --output_dir training/checkpoints/vix-kev-9b-v3-multitask \
  --multitask_rationale \
  --max_length 768 \
  --epochs 3 \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 2e-4 > training/train_v3.log 2>&1"
```

Theo dõi tiến trình huấn luyện:
```bash
docker exec -it vix-dual-9b tail -f training/train_v3.log
```

### Bước 3: Khởi chạy Serving Engine cho System 1 (`serve_kev.py`)
Container ánh xạ cổng `8002 (container) -> 8000 (host)`:

```bash
docker start vix-dual-9b

docker exec -d vix-dual-9b python3 training/serve_kev.py \
  --port 8002 \
  --checkpoint training/checkpoints/vix-kev-9b-v3-multitask
```

Kiểm tra server sẵn sàng:
```bash
curl http://localhost:8000/docs
```
Sau khi server trả về `HTTP 200`, đặt `KEV_SERVER_URL=http://<gpu-server-ip>:8000` và `USE_KEV=true` trong `.env` của Chatbot để tái tích hợp.

---

## 7. Kết quả đối chuẩn thực nghiệm

Chi tiết xem tại [`report/bao_cao_so_sanh_full_llm_vs_kev_llm.md`](report/bao_cao_so_sanh_full_llm_vs_kev_llm.md) và [`report/langfuse_agent_timing_evidence.csv`](report/langfuse_agent_timing_evidence.csv):

| Tiêu chí (Đo thực tế trên Oracle DB + Qdrant + Langfuse) | Full Cloud LLM | Kev-9B + Cloud LLM | Mức cải thiện |
|---|---:|---:|---:|
| Thời gian phản hồi TB (10 câu hỏi thực tế) | `41.56 s` | **`19.87 s`** | **Nhanh hơn `2.09x` (-52.2%)** |
| Thời gian tầng System 1 (`SafeGuard + Router`) | `14,222 ms` | **`396 ms`** | **Nhanh hơn `35.9x`** |
| Chặn câu hỏi vi phạm (`SafeGuard Block`) | `11,619 ms` | **`169 ms`** | **Nhanh hơn `68.75x`** |
| Chi phí Cloud Tokens TB / câu (6 nhóm Agent) | `26,100 tokens` | **`9,522 tokens`** | **Tiết kiệm `63.5%` token** |
