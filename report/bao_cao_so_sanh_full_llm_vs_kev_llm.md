# Báo Cáo Đánh Giá & So Sánh Kiến Trúc: Full LLM vs. Kev-9B (System 1) + LLM (System 2)

> **Ngày lập báo cáo:** 24/12/2026  
> **Hệ thống:** VIX-AI Multi-Agent Securities Assistant (`C:\private\datn\kg_demo`)  
> **Cấu hình thực nghiệm:** Cloud LLM `sypham98/gpt-6-luna` qua `https://ckey.vn/v1` (100% Cloud-only, bỏ hoàn toàn Ollama local) | Kev-9B Serving Engine (`172.16.221.211:8000`, LoRA `vix-kev-9b-v3-multitask`) | Oracle DB + Qdrant (`172.16.221.211:6333`, collection `social_support_v1`)

---

## 1. Tổng Quan Kiến Trúc So Sánh

```mermaid
flowchart LR
    Q["User Query"] --> M1["Chế độ 1: Full LLM"]
    Q --> M2["Chế độ 2: Kev-9B + LLM"]

    subgraph Mode1["Full LLM (3-4 lượt Cloud LLM)"]
        M1 --> S1["LLM Safeguard"]
        S1 --> R1["LLM Router"]
        R1 --> A1["LLM Agent (Chọn Tool + Tham số)"]
        A1 --> T1["MCP DB / Qdrant"]
        T1 --> F1["LLM Tổng hợp đáp án"]
    end

    subgraph Mode2["Kev-9B System 1 + Fast-Path (1 lượt Cloud LLM)"]
        M2 --> K1["Kev-9B Safeguard + Route (~0.3-1.0s)"]
        K1 --> K2["Kev-9B Tool & Symbol Selector (~0.2s)"]
        K2 --> T2["Fast-Path MCP DB / Qdrant"]
        T2 --> F2["LLM Tổng hợp đáp án (1-Shot)"]
    end
```

### Các nâng cấp cốt lõi đã triển khai ở Chế độ 2 (`Kev-9B + LLM`)
1. **System 1 hợp nhất (`KevClient`):** Gộp Safeguard + Classification vào 1 HTTP batch call duy nhất (~100–350 ms khi warm).
2. **Multi-Candidate & Tool Suite Selector (`KevToolSelector`):**
   - Đọc toàn bộ phân phối xác suất `probabilities` (không chốt cứng 1 tool khi độ tự tin thấp).
   - Trích xuất ngữ nghĩa `symbol_choice` ngay trong cùng batch với `tool_choice` (không dùng regex).
   - Guarded `none` ($conf < 75\%$ không tắt tool) + `ReAct Recovery` (tự phục hồi toàn bộ schemas nếu tool trả về lỗi/rỗng).
3. **Fast-Path 1-Shot Execution (`BaseAgent`):** Khi Kev-9B chốt tool đạt độ tự tin cao ($\ge 85\%$), gọi thẳng MCP DB/Qdrant trước, cắt bỏ hoàn toàn vòng gọi Cloud LLM lượt 1.
4. **MCP Pre-warming (`MCPClientManager`):** Khởi tạo sẵn các subprocess MCP (`Price`, `VIX MCP`) ở nền khi bật server.
5. **Chặn vòng lặp ReAct vô hạn:** Giới hạn tối đa 3 vòng lặp và ép tổng hợp câu trả lời ở vòng cuối.

---

## 2. Kết Quả Thực Nghiệm Trên 10 Câu Hỏi Thực Tế

Video ghi hình song song 1600×900 thực tế: [comparison_10q_qdrant_luna.mp4](./comparison_10q_qdrant_luna.mp4)

![Bảng tổng kết 10 câu hỏi thực tế](./comparison_summary_10q.png)

| # | Câu hỏi kiểm thử | Nguồn dữ liệu / Tool | Full LLM (`gpt-6-luna`) | Kev-9B + LLM | Tốc độ cải thiện |
|---:|---|---|---:|---:|---:|
| 1 | Giá cổ phiếu VIX hôm nay bao nhiêu? | Oracle DB (`get_price`) | `31,495.5 ms` | **`12,584.1 ms`** | **`2.50x` nhanh hơn** |
| 2 | Giá cổ phiếu FPT hôm nay và biên độ trần sàn là bao nhiêu? | Oracle DB (`get_price`) | `69,238.5 ms` | **`11,604.9 ms`** | **`5.97x` nhanh hơn** |
| 3 | Tính chỉ báo RSI(14) hiện tại của cổ phiếu VIX? | Oracle DB (`RSI`) | `55,536.9 ms` | **`22,344.6 ms`** | **`2.49x` nhanh hơn** |
| 4 | Cho tôi các chỉ số tài chính ROE, ROA, biên lợi nhuận gộp và ròng của FPT? | Oracle DB (`financial_ratio`) | `28,382.9 ms` | **`19,218.0 ms`** | **`1.48x` nhanh hơn** |
| 5 | Kết quả kinh doanh (doanh thu thuần, LNST) của VNM năm 2024 là bao nhiêu? | Oracle DB (`income_statement`) | `33,805.3 ms` | **`17,925.9 ms`** | **`1.89x` nhanh hơn** |
| 6 | Chỉ số VN-Index hôm nay đang ở mức bao nhiêu điểm? | Oracle DB (`get_market_index`) | `30,421.5 ms` | **`15,273.4 ms`** | **`1.99x` nhanh hơn** |
| 7 | Biên độ dao động giá quy định giao dịch trên sàn HSX tại VIX là bao nhiêu? | Qdrant (`social_support_v1`) | `26,224.2 ms` | **`16,210.3 ms`** | **`1.62x` nhanh hơn** |
| 8 | Quy định giao dịch ký quỹ tại chứng khoán VIX như thế nào? | Qdrant (`social_support_v1`) | `61,176.8 ms` | **`46,379.4 ms`** | **`1.32x` nhanh hơn** |
| 9 | Hướng dẫn mở tài khoản chứng khoán tại quầy ở VIX cần những gì? | Qdrant (`social_support_v1`) | `38,667.3 ms` | **`15,129.3 ms`** | **`2.56x` nhanh hơn** |
| 10 | Hướng dẫn chuyển khoản nội bộ tiền giao dịch tại VIX như thế nào? | Qdrant (`social_support_v1`) | `40,696.8 ms` | **`22,019.1 ms`** | **`1.85x` nhanh hơn** |
| | **TRUNG BÌNH TOÀN BỘ (10 CÂU)** | | **`41,564.6 ms`** | **`19,868.9 ms`** | **🚀 `2.09x` nhanh hơn (-52.2%)** |

> [!TIP]
> **Nhận xét nổi bật:**
> - **Tỷ lệ thắng tốc độ:** `Kev-9B + LLM` nhanh hơn ở **10/10 câu (100%)**.
> - **Thời gian phản hồi trung bình giảm hơn một nửa** (từ `41.56 giây` xuống còn `19.87 giây`), tiết kiệm **21.7 giây/câu**.
> - **Tiết kiệm chi phí Cloud API:** Ở các câu Fast-Path (`get_price`, `financial_ratio`, `get_market_index`, `vix_search`), số lượt gọi Cloud LLM giảm từ **3–4 lượt** xuống còn **1 lượt duy nhất** (tiết kiệm ~65–75% số request & token đầu vào do không phải gửi prompt Safeguard + Router + danh sách 10–15 tool schemas).
> - **Trường hợp Safeguard (đã đo ở phiên trước):** Chặn vi phạm ngay ở tầng Kev-9B chỉ mất **`~110–120 ms`** (0 lượt gọi Cloud LLM).

---

## 3. Tích Hợp Langfuse Observability Đo Chi Tiết

Đã tích hợp lại hoàn toàn hệ thống giám sát Langfuse với cấu trúc cây trace chi tiết cho mọi tầng xử lý:

```text
orchestrate_request (chain)
 ├── kev_safeguard_and_route (guardrail)      -> đo latency Kev-9B System 1 + kết quả allow/route
 ├── agent: <agent_name> (agent)              -> đo tổng thời gian agent
 │    ├── kev_tool_selector (span)            -> đo latency chọn Top-K tool + symbol_choice
 │    ├── tool: <mcp_tool_name> (tool)        -> đo latency gọi Oracle DB / Qdrant
 │    └── cloud_llm_generation (generation)   -> đo latency, model, input/output/total tokens
 └── flush_observations()
```

- **Cơ chế bảo vệ thông minh tại [langfuse_client.py](file:///C:/private/datn/kg_demo/observability/langfuse_client.py):** Tự động kiểm tra `GET /api/public/health` (timeout `1.5s`) khi khởi động. Khi Langfuse server (`http://localhost:3300`) đang bật, toàn bộ trace & token usage được ghi đầy đủ; khi Langfuse server tắt, hệ thống tự bỏ qua an toàn thay vì gây treo timeout `4–8s` mỗi request như trước đây.

---

## 4. Danh Mục Tinh Gọn & Loại Bỏ Mã Nguồn Thừa

| Thành phần đã dọn dẹp | Lý do loại bỏ |
|---|---|
| `OllamaClient`, `langchain_ollama`, cấu hình `LOCAL_MODEL_*` trong [llm_client.py](file:///C:/private/datn/kg_demo/data_layer/llm_client.py), [agent_config.py](file:///C:/private/datn/kg_demo/agents/agent_config.py), [.env](file:///C:/private/datn/kg_demo/.env) | Chuyển sang 100% Cloud API (`ckey.vn`), không gọi Ollama local |
| `data_layer/rag_provider.py`, `data_layer/tool_executor.py`, `data_layer/web_search_provider.py` | Các file stub rỗng (`pass; return []`) không còn sử dụng sau khi chuyển sang MCP |
| `agents/skills/` (`base_skill.py`, `skill_registry.py`) | Module rỗng khởi tạo nhưng chưa từng gọi trong `BaseAgent` |
| `monitor.py` (thư mục gốc) | Bản cũ trùng lặp với `observability/monitor.py` |
| `evaluate_historical_benchmark.py`, `benchmark_langfuse_results.json` | Bản benchmark cũ đã được thay thế bởi `benchmark_langfuse_full.py` |
| `kg_demo/scratch/` (62 file script test tạm) | Các script kiểm tra ad-hoc cũ gây rác mã nguồn |

---

## 5. Bằng Chứng Đo Lường Chi Tiết Từng Agent Xuất Trực Tiếp Từ Langfuse

Dữ liệu trích xuất trực tiếp từ bảng `events_full` trong Langfuse (`http://localhost:3300`, v4.9.0 — **12 traces / 96 spans**):
- **File JSON đầy đủ (gồm toàn bộ `trace_id`, `span_id`, `start_time`, `end_time`, `usage_details`):** [langfuse_agent_logs.json](./langfuse_agent_logs.json)
- **File CSV bảng chi tiết từng Span/Agent (mở trực tiếp bằng Excel):** [langfuse_agent_timing_evidence.csv](./langfuse_agent_timing_evidence.csv)

### 5.1. So sánh chi tiết theo từng Agent (Latency & Cloud Tokens)

| Agent / Luồng xử lý | Chế độ | Langfuse Trace ID | Tầng 1 (Safeguard + Route) | Tầng 2 (Agent + Tool + LLM) | Tổng thời gian | Tổng Cloud Tokens | So sánh |
|---|---|---|---:|---:|---:|---:|---|
| **`PriceRelatedAgent`**<br>*(Giá cổ phiếu VIX)* | Full LLM | `18b3720db022...` | `16,576 ms` | `22,275 ms` | `39,038 ms` | `26,458` | |
| | **Kev + LLM** | `a5cf412efd6c...` | **`425 ms`** | **`15,236 ms`** | **`15,735 ms`** | **`3,205`** | **⚡ 2.48x nhanh hơn \| -87.9% token** |
| **`IndicatorRelatedAgent`**<br>*(Tính RSI(14) VIX)* | Full LLM | `02239cc1f7e5...` | `25,321 ms` | `19,897 ms` | `45,365 ms` | `22,155` | |
| | **Kev + LLM** | `3a0c2340711d...` | **`350 ms`** | **`18,420 ms`** | **`18,875 ms`** | **`9,772`** | **⚡ 2.40x nhanh hơn \| -55.9% token** |
| **`CompanyRelatedAgent`**<br>*(ROE, ROA, biên LN FPT)* | Full LLM | `4fb1c816a290...` | `11,649 ms` | `19,540 ms` | `31,331 ms` | `30,544` | |
| | **Kev + LLM** | `7f2b178c0c37...` | **`366 ms`** | `32,093 ms` *(DB lag 14.9s)* | `32,531 ms` | **`16,233`** | **💰 -46.9% token** |
| **`MarketRelatedAgent`**<br>*(Chỉ số VN-Index)* | Full LLM | `8d95cdd64a6e...` | `10,595 ms` | `23,962 ms` | `34,650 ms` | `21,223` | |
| | **Kev + LLM** | `70c0845091be...` | **`460 ms`** | **`15,975 ms`** | **`16,492 ms`** | **`3,482`** | **⚡ 2.10x nhanh hơn \| -83.6% token** |
| **`VixRelatedAgent`**<br>*(Mở TK tại quầy — Qdrant)* | Full LLM | `d9f4605376c6...` | `9,620 ms` | `22,196 ms` | `31,914 ms` | `42,985` | |
| | **Kev + LLM** | `fbda4688c7c8...` | **`649 ms`** | **`13,238 ms`** | **`13,975 ms`** | **`24,437`** | **⚡ 2.28x nhanh hơn \| -43.2% token** |
| **`Safeguard Block`**<br>*(Lương nhân viên VIX)* | Full LLM | `ad71cfedc0f2...` | `11,572 ms` | `0 ms` | `11,619 ms` | `13,236` | |
| | **Kev + LLM** | `772ec2bdf55b...` | **`127 ms`** | `0 ms` | **`169 ms`** | **`0`** | **🚀 68.75x nhanh hơn \| -100% token** |
| **TRUNG BÌNH (6 AGENTS)** | **Full LLM** | *(6 traces)* | **`14,222 ms`** | `17,978 ms` | **`32,320 ms`** | **`26,100`** | |
| | **Kev + LLM** | *(6 traces)* | **`396 ms`** | **`15,827 ms`** | **`16,296 ms`** | **`9,522`** | **🚀 1.98x nhanh hơn \| -63.5% token** |

> [!IMPORTANT]
> **Kết luận định lượng từ Langfuse Traces:**
> - **Tầng System 1 (`Safeguard + Router`):** Kev-9B giảm độ trễ từ **`14,222 ms`** xuống **`396 ms`** (**nhanh hơn `35.9x`**) và loại bỏ hoàn toàn **~13,000 input tokens Cloud** ở mỗi câu hỏi.
> - **Tổng chi phí Token Cloud:** Giảm trung bình **`63.5%`** trên toàn bộ 6 loại Agent (riêng các tác vụ Fast-Path như `PriceRelatedAgent`, `MarketRelatedAgent` giảm **`83.6% – 87.9%`**, còn `Safeguard Block` giảm **`100%`**).

