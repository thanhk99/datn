import os
import json
from observability.monitor import observe_span
from data_layer.kev_tool_selector import KevToolSelector

_USE_KEV_TOOL_SELECTOR = os.getenv("USE_KEV_TOOL_SELECTOR", "true").lower().strip() == "true"
_tool_selector_instance = None

# Các tool đơn tham số 'symbol' có thể chạy Fast-Path (bỏ qua vòng gọi DeepSeek lượt 1)
_FAST_PATH_SYMBOL_TOOLS = {
    "get_price",
    "company_margin_at_vix",
    "get_symbol_information",
    "get_company_info",
    "get_company_board_members",
    "get_shareholders_summary",
    "get_company_business",
    "get_stock_exchange",
    "get_company_information_and_business",
    "financial_ratio",
    "get_vix_reports",
    "get_news_by_symbol",
    "company_event",
}

# Các tool không yêu cầu tham số đầu vào
_FAST_PATH_NOARG_TOOLS = {
    "get_market_index",
    "get_current_market_liquidity",
    "get_market_commentary",
    "get_market_news",
    "get_foreign_trade",
    "get_index_impact",
    "get_bank_interest_rate",
}

# Các tool nhận trực tiếp câu hỏi gốc làm tham số 'query'
_FAST_PATH_QUERY_TOOLS = {
    "vix_search",
}


def _is_tool_result_failed(tool_result) -> bool:
    res_str = str(tool_result).strip().lower()
    return (
        "không tìm thấy" in res_str
        or "không có dữ liệu" in res_str
        or "no data" in res_str
        or "error" in res_str
        or "failed" in res_str
        or "lỗi" in res_str
        or len(res_str) == 0
    )

def get_tool_selector():
    global _tool_selector_instance
    if _tool_selector_instance is None and _USE_KEV_TOOL_SELECTOR:
        _tool_selector_instance = KevToolSelector()
    return _tool_selector_instance

class BaseAgent:
    def __init__(self, agent_name: str, system_prompt: str, config: dict = None):
        self.agent_name = agent_name
        self.system_prompt = system_prompt
        self.config = config or {}
        self.use_tool_selector = _USE_KEV_TOOL_SELECTOR

    @observe_span(as_type="agent", name_fn=lambda self, *args, **kwargs: f"agent: {self.agent_name}")
    def run(self, query: str, chat_history: list, data_aggregator, llm_client):
        # Apply Memory config
        memory_limit = self.config.get("memory", 10)
        if chat_history and memory_limit > 0:
            chat_history = chat_history[-memory_limit:]
            
        mcp_groups = self.config.get("mcp", [])
        max_iter = self.config.get("max_iterations", 5)
        
        # Không tự động kéo RAG/Web trước — để LLM chủ động gọi Tool SQL/API trước
        # RAG và Web Search đã được cấu hình như MCP Tool riêng, LLM sẽ tự gọi khi cần
        context = None
        
        # Load tool schemas for MCP groups
        tool_schemas = data_aggregator.mcp.tool_registry.get_schemas_for_groups(mcp_groups)

        # Tiền chọn công cụ qua Kev-9B Tool Selector (Pha 2: Multi-Candidate & Tool Suite + Fast-Path 1-Shot)
        active_schemas = tool_schemas
        decision = None
        selector = get_tool_selector()
        if selector and tool_schemas and len(tool_schemas) > 1:
            decision = selector.select_candidates(query, tool_schemas, chat_history)
            status = decision.get("status")
            if status in ("selected", "multi_candidate") and decision.get("tools"):
                active_schemas = decision["tools"]
            elif status == "none":
                active_schemas = []
            else:
                active_schemas = tool_schemas
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query}
        ]

        # Fast-Path 1-Shot Execution: Khi Kev-9B đã chốt 1 tool tự tin cao (>=85%) + trích xuất đúng mã CK,
        # gọi thẳng MCP DB trước để cắt bỏ hoàn toàn vòng gọi LLM lượt 1 (từ 2 lượt LLM -> 1 lượt LLM duy nhất)
        if decision and decision.get("status") == "selected" and decision.get("tool"):
            fp_tool = decision["tool"].get("name", "")
            fp_args = None
            sym = decision.get("extracted_symbol")
            sym_conf = decision.get("symbol_confidence", 0.0)
            if fp_tool in _FAST_PATH_SYMBOL_TOOLS and sym and sym_conf >= 0.70:
                fp_args = {"symbol": sym}
            elif fp_tool in _FAST_PATH_NOARG_TOOLS:
                fp_args = {}
            elif fp_tool in _FAST_PATH_QUERY_TOOLS:
                fp_args = {"query": query}

            if fp_args is not None:
                print(f"⚡ [Fast-Path MCP] {fp_tool}({fp_args}) (bỏ qua LLM lượt 1)", flush=True)
                fp_result = data_aggregator.mcp.execute(
                    tool_name=fp_tool,
                    arguments=fp_args,
                    groups=mcp_groups
                )
                print(f"📦 [MCP Tool Result] Nhận {len(str(fp_result))} ký tự dữ liệu từ tool.", flush=True)
                if not _is_tool_result_failed(fp_result):
                    fp_call_id = "call_fastpath_1"
                    messages.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": fp_call_id, "name": fp_tool, "arguments": fp_args}]
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": fp_call_id,
                        "name": fp_tool,
                        "content": fp_result
                    })
                    # Chỉ gọi LLM 1 lần duy nhất để tổng hợp câu trả lời cuối
                    final_res = llm_client.generate_with_tools(
                        messages=messages,
                        tool_schemas=[],
                        context=context,
                        chat_history=chat_history
                    )
                    return final_res.get("content", "")
                else:
                    print(f"🔄 [Fast-Path Fallback] Tool '{fp_tool}' lỗi/rỗng, chuyển về luồng ReAct đầy đủ.", flush=True)
                    active_schemas = tool_schemas
        
        max_iter = min(max_iter, 3)
        for i in range(max_iter):
            # Ở vòng cuối cùng, ép tổng hợp câu trả lời thay vì gọi thêm tool lặp vô hạn
            iter_schemas = active_schemas if i < max_iter - 1 else []
            result = llm_client.generate_with_tools(
                messages=messages, 
                tool_schemas=iter_schemas, 
                context=context,
                chat_history=chat_history
            )
            
            if not result.get("tool_calls"):
                # No more tools to call, this is the final answer
                return result.get("content", "")
            
            # Record assistant message with tool calls (useful for history)
            messages.append({"role": "assistant", "content": result.get("content", ""), "tool_calls": result["tool_calls"]})
            
            # Execute tool calls
            for tc in result["tool_calls"]:
                tool_name = tc.get("name", "")
                tool_args = tc.get("arguments", {})
                print(f"🔧 [MCP Tool Call] {tool_name}({tool_args})", flush=True)
                tool_result = data_aggregator.mcp.execute(
                    tool_name=tool_name,
                    arguments=tool_args,
                    groups=mcp_groups
                )
                print(f"📦 [MCP Tool Result] Nhận {len(str(tool_result))} ký tự dữ liệu từ tool.", flush=True)
                
                # ReAct Self-Healing: Nếu tool trả về dữ liệu rỗng hoặc lỗi và danh sách schemas đang bị hạn chế,
                # phục hồi toàn bộ tool_schemas của agent cho các vòng lặp tiếp theo để LLM thử phương án khác
                if _is_tool_result_failed(tool_result) and len(active_schemas) < len(tool_schemas):
                    print(f"🔄 [ReAct Recovery] Tool '{tool_name}' không có kết quả hợp lệ. Mở rộng lại toàn bộ {len(tool_schemas)} tools cho bước tiếp theo.", flush=True)
                    active_schemas = tool_schemas

                # Append tool result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": tc["name"],
                    "content": tool_result
                })
                
        # Fallback if max iterations reached without returning
        return llm_client.generate(self.system_prompt + "\nQuery: " + query, context, messages)
