# BÁO CÁO TỔNG QUÁT DỰ ÁN HỆ THỐNG MULTI-AGENTS KẾT HỢP RAG

*(Mẫu báo cáo chuẩn hóa dựa trên tài liệu Agenda & Technical, đã tuân thủ các quy định về bảo mật dữ liệu)*

---

## 1. TỔNG QUAN CÔNG NGHỆ (TECHNOLOGY STACK)
Hệ thống được thiết kế theo kiến trúc Multi-Agents kết hợp RAG (Retrieval-Augmented Generation), vận hành trên các nền tảng công nghệ sau:

*   **Ngôn ngữ & Framework:** Python, Langchain.
*   **Mô hình Ngôn ngữ (LLM):** Sử dụng các mô hình LLM nhằm cung cấp khả năng suy luận, phân loại ý định (intent classification) và sinh văn bản cho Agent. Các mô hình hỗ trợ cho RAG:
    *   *Embedding Model:* bge-m3 
    *   *Reranker Model:* models--namdp-ptit--ViRanker
*   **Cơ sở dữ liệu (Database):** 
    *   *Relational DB (DataHub):* Oracle
    *   *Vector Database:* Qdrant
*   **Giám sát & Observability:** Langfuse (Self-hosted) kết hợp các custom decorators (`@observe_span`, `@observe_generation`) để thu thập metrics, log và trace.
*   **External APIs:** Tích hợp các dịch vụ tìm kiếm (Web Search).

---

## 2. LỘ TRÌNH VÀ CÁC GIAI ĐOẠN TRIỂN KHAI
Dự án được chia thành 5 giai đoạn (Phase) chính với tổng thời gian dự kiến từ **18 đến 23 tuần** (~ 4.5 đến 5.5 tháng). 

### Phase 1: Nền tảng & Cốt lõi (Core Framework & Orchestration) 
*   **Thời gian ước tính:** 2 - 3 Tuần
*   **Mục tiêu chính:** Hoàn thiện Router, Orchestrator hoạt động, kết nối LLM.
*   **Nội dung công việc:** Xây dựng giao diện User Interfaces (CLI). Thiết lập Agent Orchestration Layer (Orchestrator, Router Agent, SafeGuard Agent, Prompt Manager) và tích hợp LLM Client cơ bản.
*   **Tiêu chí hoàn thành (DoD):** Agents đảm bảo tính an toàn, điều hướng câu hỏi chính xác và chống lại được Prompt Injection.

### Phase 2: Tích hợp Dữ liệu (Data Integration)
*   **Thời gian ước tính:** 5 - 6 Tuần
*   **Mục tiêu chính:** Đồng bộ dữ liệu liên tục về DataHub (Oracle).
*   **Nội dung công việc:** Xây dựng luồng tích hợp dữ liệu, đảm bảo tính toàn vẹn và dữ liệu luôn được cập nhật realtime/near-realtime.
*   **Tiêu chí hoàn thành (DoD):** Flow đồng bộ chạy tự động, xử lý mượt mà và không rớt gói dữ liệu.

### Phase 3: Pipeline Dữ liệu & RAG (Data & RAG Pipeline)
*   **Thời gian ước tính:** 4 - 5 Tuần
*   **Mục tiêu chính:** Vector hóa tài liệu đưa vào Qdrant (Vector Store).
*   **Nội dung công việc:** Thiết lập luồng thu thập dữ liệu phi cấu trúc. Xử lý làm sạch, chunking, embedding và lưu trữ vào CSDL Vector.
*   **Tiêu chí hoàn thành (DoD):** Hoàn thiện làm sạch dữ liệu thô, chunking, embedding và retrieval chính xác.

### Phase 4: Giám sát & Vận hành (Observability & Production Readiness)
*   **Thời gian ước tính:** 1 Tuần
*   **Mục tiêu chính:** Tracing & Logging toàn hệ thống.
*   **Nội dung công việc:** Thiết lập hệ thống giám sát toàn diện với Langfuse. Đánh giá hiệu năng và tinh chỉnh hệ thống chuẩn bị cho môi trường Production.
*   **Tiêu chí hoàn thành (DoD):** 100% LLM requests được trace trên Langfuse; Có Dashboard theo dõi Latency, Token usage trực quan.

### Phase 5: Tích hợp MCP Tools
*   **Thời gian ước tính:** 6 - 8 Tuần
*   **Mục tiêu chính:** Agent sử dụng tool để trả lời tự động.
*   **Nội dung công việc:** Định nghĩa, phát triển và cấu hình các công cụ MCP (RAG Provider, SQLDB, Web Search). Tích hợp Agents với Tools.
*   **Tiêu chí hoàn thành (DoD):** Agent tự động gọi đúng tool dựa trên intent; Thiết kế tool truy vấn dữ liệu hoạt động ổn định.

---

## 3. MẪU FORM BÁO CÁO ĐỊNH KỲ (DÀNH CHO CÁC MODULE)
*Để đảm bảo quy định về an toàn và bảo mật thông tin, các báo cáo chuyên đề cần tuân thủ cấu trúc sau:*

1. **Báo Cáo Cấu Trúc Luồng (Prompt Guide):** 
   * Trình bày về logic và cấu trúc luồng định tuyến.
   * *Bảo mật:* KHÔNG đi sâu vào chi tiết nội dung các Prompt.
2. **Báo Cáo Tích Hợp Tool (MCP_Tool):** 
   * Cung cấp danh sách Tool và mục đích sử dụng.
   * *Bảo mật:* KHÔNG trình bày chi tiết logic/code bên trong Tool.
3. **Báo Cáo Truy Vấn Dữ Liệu (SQL):** 
   * Trình bày các Use-case/Case SQL phục vụ tính năng.
   * *Bảo mật:* KHÔNG liệt kê danh sách/schema của các bảng trong CSDL.
4. **Báo Cáo Kiến Trúc RAG:** 
   * Trình bày kỹ thuật RAG, model sử dụng, phương pháp chunking.
   * *Bảo mật:* KHÔNG đính kèm dữ liệu Raw (dữ liệu thô).

*(Lưu ý chung: Các báo cáo sẽ hoàn toàn KHÔNG CUNG CẤP thông tin liên quan đến các Tool Crawl và chi tiết Pipeline ETL+CDC).*
