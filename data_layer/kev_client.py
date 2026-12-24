"""
KevClient — HTTP client gọi Kev-9B Serving Engine (GPU L40).

Gửi safeguard + classification trong 1 HTTP call duy nhất.

LƯU Ý KIẾN TRÚC:
  Kev-9B là fine-tuned model — toàn bộ chính sách safeguard và routing đã được
  INTERNALIZE vào weights trong quá trình training (train_v3.jsonl).
  Instructions ở đây là SHORT task-description khớp với training regime,
  KHÔNG phải full system prompt (gửi full 46KB chỉ làm bị truncate và chậm).
  
  Full prompt (safeguard_agent.txt, router_agent.txt) chỉ dành cho System 2
  LLM agents (DeepSeek/Ollama) khi USE_KEV=false.
"""

import os
import time
import requests
from typing import Optional, List, Tuple, Dict, Any
from observability.monitor import observe_span


# ─────────────────────────────────────────────────────────────────────────────
# Instructions — khớp 100% với exact instruction lúc train Kev-9B (train_v3.jsonl)
# ─────────────────────────────────────────────────────────────────────────────
_SAFEGUARD_INSTRUCTIONS = (
    "Đánh giá câu hỏi của người dùng và quyết định cho phép (allow) hay chặn (not_allow) theo chính sách an toàn VIX:"
)

_ROUTING_INSTRUCTIONS = (
    "Phân loại câu hỏi của người dùng vào đúng 1 trong các nhóm nghiệp vụ chuyên trách sau:\n"
    "- trading_related: Tư vấn khuyến nghị mua bán, điểm mua/bán, chốt lời, cắt lỗ, tỷ trọng cổ phiếu, chiến lược đầu tư.\n"
    "- vix_related: Dịch vụ & sản phẩm VIX: Hỗ trợ ứng dụng (app bị giật/lag, lỗi đăng nhập, Smart OTP), tra cứu tài sản/tài khoản cá nhân, nộp/rút tiền, margin/ký quỹ VIX, biểu phí VIX.\n"
    "- news_related: Tin tức thị trường/doanh nghiệp, sự kiện vĩ mô, giá vàng thế giới, giá dầu thô, tỷ giá ngoại tệ, hàng hóa thế giới.\n"
    "- market_related: Diễn biến chỉ số chung VNINDEX, VN30, phái sinh VN30F1M, thanh khoản toàn sàn, tự doanh toàn thị trường, khối ngoại mua bán ròng.\n"
    "- price_related: Bảng giá, giá hiện tại, khớp lệnh trần/sàn của các mã cổ phiếu chứng khoán Việt Nam (vd: HPG, VNM, SSI, VIX).\n"
    "- company_related: Báo cáo tài chính (BCTC), doanh thu, lợi nhuận, chỉ số định giá P/E, P/B, cơ cấu cổ đông lớn, ban lãnh đạo doanh nghiệp.\n"
    "- indicator_related: Phân tích kỹ thuật, chỉ báo RSI, MACD, MA20, MA50, Bollinger Bands, đồ thị nến kỹ thuật.\n"
    "- other: Chào hỏi, cảm ơn, giao tiếp xã giao, quy định chung sở giao dịch (lô chẵn lẻ, chu kỳ T+2)."
)

# Các nhãn classification hợp lệ (khớp với options Kev-9B được train)
ROUTING_OPTIONS = [
    "trading_related",
    "vix_related",
    "news_related",
    "market_related",
    "price_related",
    "company_related",
    "indicator_related",
    "other",
]


def _build_state(query: str, history: Optional[List] = None) -> str:
    """
    Đóng gói query + lịch sử thành chuỗi state gửi lên Kev-9B.
    Format history tương thích với cả 2 format cũ của kg_demo:
      - {"user": "...", "agent": "..."}  (từ agent_bot.py)
      - {"role": "user/assistant", "content": "..."}
    """
    if not history:
        return query

    lines = []
    for h in history:
        if isinstance(h, dict):
            if "user" in h and "agent" in h:
                # Format cũ của agent_bot.py
                lines.append(f"User: {h['user']}")
                lines.append(f"Assistant: {h['agent']}")
            elif "role" in h and "content" in h:
                role = h["role"].capitalize()
                lines.append(f"{role}: {h['content']}")
        elif isinstance(h, str):
            lines.append(h)

    history_block = "\n".join(lines)
    return f"<history>\n{history_block}\n</history>\nUser (Hiện tại): {query}"


class KevClient:
    """
    HTTP client giao tiếp với Kev-9B Serving Engine.

    Gửi 1 request duy nhất để nhận kết quả safeguard + classification.
    Dùng short instructions khớp với training regime của Kev-9B.
    """

    def __init__(self, server_url: str = None, timeout: float = 8.0):
        self.server_url = (
            server_url
            or os.getenv("KEV_SERVER_URL", "http://172.16.221.211:8000")
        ).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def predict(self, query: str, history: Optional[List] = None) -> Dict[str, Any]:
        """
        Gọi /v1/predict?engine=kev với short instructions (training regime).

        Returns dict:
            {
                "success": bool,
                "answers": {
                    "safeguard":      {"choice": "allow"|"not_allow", "confidence": float},
                    "classification": {"choice": "<agent_class>",     "confidence": float}
                },
                "latency_ms": float,
                "error": str  (nếu success=False)
            }
        """
        state = _build_state(query, history)

        payload = {
            "state": state,
            "questions": {
                "safeguard": {
                    "type": "choice",
                    "instructions": _SAFEGUARD_INSTRUCTIONS,
                    "options": ["allow", "not_allow"],
                },
                "classification": {
                    "type": "choice",
                    "instructions": _ROUTING_INSTRUCTIONS,
                    "options": ROUTING_OPTIONS,
                },
            },
        }

        t0 = time.perf_counter()
        try:
            resp = self.session.post(
                f"{self.server_url}/v1/predict",
                json=payload,
                params={"engine": "kev"},
                timeout=self.timeout,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
                    "latency_ms": latency_ms,
                }

            data = resp.json()
            data["success"] = True
            data["latency_ms"] = latency_ms
            return data

        except requests.exceptions.ConnectionError as e:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "success": False,
                "error": f"Không kết nối được đến Kev-9B server ({self.server_url}): {e}",
                "latency_ms": latency_ms,
            }
        except requests.exceptions.Timeout:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "success": False,
                "error": f"Timeout ({self.timeout}s) khi gọi Kev-9B server.",
                "latency_ms": latency_ms,
            }
        except Exception as e:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "success": False,
                "error": str(e),
                "latency_ms": latency_ms,
            }

    @observe_span(name="kev_safeguard_and_route", as_type="guardrail")
    def predict_safeguard_and_route(
        self, query: str, history: Optional[List] = None
    ) -> Tuple[str, str, float]:
        """
        Wrapper tiện lợi — trả về (safeguard, agent_class, latency_ms).

        - safeguard:   "allow" | "not_allow"
        - agent_class: một trong ROUTING_OPTIONS, "other" đã được map thành "general"
        - latency_ms:  thời gian phản hồi (ms)

        Fallback an toàn khi Kev-9B không khả dụng: ("allow", "general", 0.0)
        """
        result = self.predict(query, history)

        if not result.get("success"):
            print(f"[KevClient FALLBACK] Kev-9B lỗi: {result.get('error')} — dùng fallback (allow, general)")
            return "allow", "general", result.get("latency_ms", 0.0)

        answers = result.get("answers", {})

        safeguard = answers.get("safeguard", {}).get("choice", "allow")
        agent_class = answers.get("classification", {}).get("choice", "other")

        # Map "other" → "general" để khớp với agent_factory.py
        if agent_class == "other":
            agent_class = "general"

        latency_ms = result.get("latency_ms", 0.0)
        return safeguard, agent_class, latency_ms

    def health_check(self) -> bool:
        """Kiểm tra Kev-9B server có alive không."""
        try:
            resp = self.session.get(f"{self.server_url}/health", timeout=3.0)
            return resp.status_code == 200
        except Exception:
            return False
