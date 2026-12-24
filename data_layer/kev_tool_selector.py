"""
KevToolSelector — Tầng chọn công cụ Đa Tầng (Multi-Stage / Multi-Candidate Tool Selection).
========================================================================================

Cơ chế nâng cấp:
  1. Ánh xạ danh sách tool_schemas thành các ký tự phân biệt (A, B, C... none).
  2. Gửi mô tả ngắn gọn của các tools vào Kev-9B serving engine.
  3. Đọc toàn bộ phân phối xác suất (probabilities & confidence).
  4. Cơ chế Top-K Candidate Selection:
     - Nếu Top-1 Confidence >= 85% và Margin >= 25%: Chốt 1 công cụ duy nhất (Fast Path).
     - Nếu Top-1 < 85% hoặc Margin < 25%: Giữ lại Top 2 - 3 công cụ có xác suất cao nhất.
     - Nếu Top-1 là 'none' nhưng Conf < 75%: Không loại bỏ tools, chuyển sang Top công cụ tiềm năng.
  5. Mở rộng Tool Suite (Cụm công cụ tương đương):
     - Bộ Báo cáo Tài chính: [income_statement, balance_sheet, cashflow]
     - Bộ Giá: [get_price, get_price_history]
     - Bộ VIX: [company_margin_at_vix, vix_search]
  6. Chuyển danh sách Top-K cho LLM (DeepSeek) để LLM chọn lựa và điền tham số chính xác.
"""

import os
import string
import requests
from typing import List, Dict, Any, Optional, Set
from observability.monitor import observe_span


# Các cụm công cụ tương đương thường xuyên đi cùng nhau
TOOL_SUITES = {
    "financial_statements": {"income_statement", "balance_sheet", "cashflow", "financial_ratio"},
    "price_suite": {"get_price", "get_price_history"},
    "vix_suite": {"company_margin_at_vix", "vix_search"},
    "news_suite": {"get_market_news", "get_news_by_symbol", "web_search_internet"},
    "company_overview": {"get_company_info", "get_company_board_members", "get_shareholders_summary"},
}



class KevToolSelector:
    def __init__(self, server_url: str = None, timeout: float = 5.0):
        self.server_url = (
            server_url
            or os.getenv("KEV_SERVER_URL", "http://172.16.221.211:8000")
        ).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    @observe_span(name="kev_tool_selector", as_type="span")
    def select_candidates(
        self,
        query: str,
        tool_schemas: List[Dict[str, Any]],
        history: list = None,
        top_k: int = 3,
        conf_threshold: float = 0.85,
    ) -> Dict[str, Any]:
        """
        Dùng Kev-9B để chọn lọc Top-K công cụ tiềm năng nhất từ danh sách tool_schemas.

        Returns dict:
            {
                "status": "selected" | "multi_candidate" | "none" | "fallback",
                "tool": <schema chính> | None,
                "tools": [<danh sách 1-3 schemas tiềm năng>],
                "confidence": float,
                "margin": float,
                "ranked": [(tool_name, prob), ...]
            }
        """
        if not tool_schemas:
            return {"status": "none", "tool": None, "tools": []}

        # Nếu chỉ có 1 tool thì trả về ngay
        if len(tool_schemas) == 1:
            return {
                "status": "selected",
                "tool": tool_schemas[0],
                "tools": [tool_schemas[0]],
                "confidence": 1.0,
                "margin": 1.0,
            }

        letters = list(string.ascii_uppercase)
        tool_map: Dict[str, Dict[str, Any]] = {}
        schema_by_name: Dict[str, Dict[str, Any]] = {}
        lines = []

        for i, schema in enumerate(tool_schemas[: len(letters)]):
            letter = letters[i]
            tool_name = schema.get("name", f"tool_{i}")
            schema_by_name[tool_name] = schema
            desc = schema.get("description", "").strip().split("\n")[0]
            if len(desc) > 120:
                desc = desc[:117] + "..."
            lines.append(f"{letter}: {tool_name} ({desc})")
            tool_map[letter] = schema

        lines.append("none: Không cần sử dụng công cụ nào (chào hỏi, kiến thức chung, hoặc không có công cụ phù hợp)")
        options = list(tool_map.keys()) + ["none"]

        instructions = (
            "Dựa vào câu hỏi của người dùng, hãy chọn công cụ phù hợp nhất để xử lý:\n"
            + "\n".join(lines)
        )

        state = query
        if history:
            recent = history[-2:]
            history_str = " | ".join(
                [f"User: {h['user']}" if isinstance(h, dict) and "user" in h else str(h) for h in recent]
            )
            state = f"[Lịch sử gần nhất: {history_str}]\nUser (Hiện tại): {query}"

        # Tìm các từ 3 chữ cái ASCII trong câu hỏi (ứng viên mã chứng khoán) để Kev-9B chọn ngữ nghĩa cùng 1 batch
        symbol_candidates = []
        seen_syms = set()
        for raw_tok in query.split():
            tok = raw_tok.strip(".,?!:;()[]\"'").upper()
            if len(tok) == 3 and tok.isascii() and tok.isalpha() and tok not in seen_syms:
                seen_syms.add(tok)
                symbol_candidates.append(tok)
                if len(symbol_candidates) >= 8:
                    break

        questions_payload: Dict[str, Any] = {
            "tool_choice": {
                "type": "choice",
                "instructions": instructions,
                "options": options,
            }
        }

        sym_letter_map: Dict[str, str] = {}
        if symbol_candidates:
            sym_lines = []
            for idx_s, sym in enumerate(symbol_candidates):
                ltr = letters[idx_s]
                sym_letter_map[ltr] = sym
                sym_lines.append(f"{ltr}: {sym}")
            sym_lines.append("none: Không có mã cổ phiếu cụ thể")
            questions_payload["symbol_choice"] = {
                "type": "choice",
                "instructions": (
                    "Chọn mã cổ phiếu chính mà người dùng đang hỏi thông tin "
                    "(không chọn tên công ty chứng khoán VIX nếu người dùng đang hỏi về mã cổ phiếu khác tại VIX):\n"
                    + "\n".join(sym_lines)
                ),
                "options": list(sym_letter_map.keys()) + ["none"],
            }

        payload = {
            "state": state,
            "questions": questions_payload,
        }

        try:
            resp = self.session.post(
                f"{self.server_url}/v1/predict",
                json=payload,
                params={"engine": "kev"},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                answers = data.get("answers", {})
                choice_res = answers.get("tool_choice", {})
                choice = choice_res.get("choice", "none")
                conf = choice_res.get("confidence", 0.0)
                probs = choice_res.get("probabilities", {})
                latency = data.get("latency_ms", 0.0)

                # Trích xuất mã cổ phiếu từ kết quả batch của Kev-9B (không dùng regex)
                extracted_symbol = None
                symbol_conf = 0.0
                sym_res = answers.get("symbol_choice")
                if sym_res:
                    sym_ch = sym_res.get("choice", "none")
                    symbol_conf = sym_res.get("confidence", 0.0)
                    if sym_ch in sym_letter_map:
                        extracted_symbol = sym_letter_map[sym_ch]

                # Sắp xếp các lựa chọn theo xác suất giảm dần
                sorted_opts = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                margin = (
                    (sorted_opts[0][1] - sorted_opts[1][1])
                    if len(sorted_opts) > 1
                    else sorted_opts[0][1]
                )

                # Trường hợp 1: Top choice là 'none'
                if choice == "none":
                    if conf >= 0.75:
                        print(
                            f"🎯 [Kev Tool Selector] Quyết định: KHÔNG cần dùng tool "
                            f"(conf={conf*100:.1f}%, latency={latency:.1f}ms)",
                            flush=True,
                        )
                        return {
                            "status": "none",
                            "tool": None,
                            "tools": [],
                            "confidence": conf,
                            "margin": margin,
                        }
                    else:
                        # 'none' nhưng độ tự tin thấp -> Không bỏ rơi tools, lấy các non-none tools có xác suất cao nhất
                        non_none_tools = [
                            tool_map[opt]
                            for opt, p in sorted_opts
                            if opt in tool_map and p > 0.05
                        ][:top_k]
                        if non_none_tools:
                            print(
                                f"⚠️ [Kev Tool Selector] 'none' độ tự tin thấp ({conf*100:.1f}%), "
                                f"giữ lại {len(non_none_tools)} tools tiềm năng: {[t['name'] for t in non_none_tools]}",
                                flush=True,
                            )
                            return {
                                "status": "multi_candidate",
                                "tool": non_none_tools[0],
                                "tools": non_none_tools,
                                "confidence": conf,
                                "margin": margin,
                            }
                        return {"status": "none", "tool": None, "tools": []}

                # Trường hợp 2: Top choice là một tool cụ thể
                primary_tool = tool_map.get(choice)
                if not primary_tool:
                    return {"status": "fallback", "tool": None, "tools": tool_schemas}

                # Kiểm tra điều kiện Fast-Path (Độ tự tin rất cao)
                is_super_confident = (conf >= conf_threshold) and (margin >= 0.25)
                candidate_tools = [primary_tool]

                if not is_super_confident:
                    # Thu nạp thêm Top 2 - Top 3 tool có xác suất đáng kể (prob >= 0.10)
                    for opt, p in sorted_opts[1:]:
                        if len(candidate_tools) >= top_k:
                            break
                        if opt in tool_map and opt != choice and p >= 0.10:
                            candidate_tools.append(tool_map[opt])

                # Mở rộng Tool Suite nếu độ tự tin chưa đạt mức tuyệt đối (không dùng regex/từ khóa cứng)
                if not is_super_confident:
                    cand_names = {t["name"] for t in candidate_tools}
                    for suite_name, suite_tools in TOOL_SUITES.items():
                        if cand_names.intersection(suite_tools):
                            for st in suite_tools:
                                if st in schema_by_name and schema_by_name[st] not in candidate_tools:
                                    candidate_tools.append(schema_by_name[st])

                names = [t["name"] for t in candidate_tools]
                status_str = "selected" if len(candidate_tools) == 1 else "multi_candidate"
                print(
                    f"🎯 [Kev Tool Selector] {status_str.upper()}: {names} "
                    f"(Top-1 conf={conf*100:.1f}%, margin={margin*100:.1f}%, latency={latency:.1f}ms)",
                    flush=True,
                )

                return {
                    "status": status_str,
                    "tool": primary_tool,
                    "tools": candidate_tools,
                    "confidence": conf,
                    "margin": margin,
                    "extracted_symbol": extracted_symbol,
                    "symbol_confidence": symbol_conf,
                    "ranked": [(tool_map[k]["name"], v) for k, v in sorted_opts if k in tool_map],
                }

            else:
                print(f"[KevToolSelector WARNING] HTTP {resp.status_code}, fallback cho LLM chọn tool.", flush=True)
                return {"status": "fallback", "tool": None, "tools": tool_schemas}

        except Exception as e:
            print(f"[KevToolSelector WARNING] Lỗi kết nối ({e}), fallback cho LLM chọn tool.", flush=True)
            return {"status": "fallback", "tool": None, "tools": tool_schemas}

    def select_tool(
        self, query: str, tool_schemas: List[Dict[str, Any]], history: list = None
    ) -> Dict[str, Any]:
        """
        Wrapper tương thích ngược với API cũ.
        Trả về dictionary gồm cả 'tool' (primary) và 'tools' (danh sách candidates).
        """
        decision = self.select_candidates(query, tool_schemas, history)
        return decision
