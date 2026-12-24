import os
from dotenv import load_dotenv

load_dotenv()

# ==============================================================================
# QUẢN LÝ MODEL (CLOUD ONLY — CKEY.VN)
# ==============================================================================
ACTIVE_MODEL_ENV = "cloud"
CLOUD_MODEL_NAME = os.getenv("CLOUD_MODEL_NAME", "gpt-6-luna").strip()

def get_model(role_type: str) -> str:
    """
    Luôn trả về Cloud model (đã bỏ hoàn toàn gọi LLM local/Ollama).
    """
    return CLOUD_MODEL_NAME

# ==============================================================================
# CẤU HÌNH CHO TỪNG AGENT
# ==============================================================================
AGENT_CONFIGS = {
    "routing": {
        "model": get_model("routing"),
        "temperature": 0
    },
    "safeguard": {
        "model": get_model("safeguard"),
        "temperature": 0.2,
        "top_p": 0.75,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.5,
        "max_iterations": 5,
        "memory": 4
    },
    "respond_unsafe": {
        "model": get_model("respond_unsafe"),
        "temperature": 0,
        "top_p": 1,
        "memory": 4
    },
    "indicator_related": {
        "model": get_model("indicator_related"),
        "temperature": 0,
        "top_p": 1,
        "max_iterations": 10,
        "tools": ["showIndicator"],
        "mcp": ["TA MCP"]
    },
    "price_related": {
        "model": get_model("price_related"),
        "max_tokens": 128000,
        "reasoning_effort": "low",
        "verbosity": "low",
        "max_iterations": 5,
        "memory": 4,
        "mcp": ["Price", "TA MCP"]
    },
    "company_related": {
        "model": get_model("company_related"),
        "max_tokens": 128000,
        "reasoning_effort": "low",
        "verbosity": "low",
        "max_iterations": 5,
        "memory": 4,
        "mcp": ["Company", "FS MCP", "VIX MCP"]
    },
    "market_related": {
        "model": get_model("market_related"),
        "temperature": 0,
        "max_tokens": 8192,
        "reasoning_effort": "low",
        "verbosity": "medium",
        "max_iterations": 10,
        "memory": 4,
        "mcp": ["Market MCP"]
    },
    "trading_related": {
        "model": get_model("trading_related"),
        "top_p": 1,
        "max_iterations": 5,
        "memory": 4,
        "tools": ["retrieveTradingRegulation"],
        "mcp": ["TA MCP"]
    },
    "news_related": {
        "model": get_model("news_related"),
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 128000,
        "reasoning_effort": "low",
        "verbosity": "low",
        "max_iterations": 5,
        "memory": 4,
        "mcp": ["News", "VIX MCP"]
    },
    "general": {
        "model": get_model("general"),
        "temperature": 0.1,
        "max_tokens": 8192,
        "reasoning_effort": "low",
        "verbosity": "low",
        "memory": 4,
        "mcp": ["VIX MCP"]
    },
    "policy_related": {
        "model": get_model("policy_related"),
        "temperature": 0,
        "max_tokens": 128000,
        "reasoning_effort": "low",
        "verbosity": "low",
        "mcp": ["VIX", "Price MCP"]
    },
    "vix_related": {
        "model": get_model("vix_related"),
        "temperature": 0.1,
        "max_tokens": 8192,
        "reasoning_effort": "low",
        "verbosity": "low",
        "memory": 4,
        "mcp": ["VIX MCP"]
    }
}
