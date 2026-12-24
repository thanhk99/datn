import json
import os

TOOL_GROUP_MAP = {
    # Company MCP
    "get_stock_exchange": "Company",
    "get_company_board_members": "Company",
    "get_company_info": "Company",
    "get_sub_company": "Company",
    "get_shareholders_summary": "Company",
    "get_company_business": "Company",
    "get_securities_company": "Company",
    "financial_ratio": "Company",
    "get_company_information_and_business": "Company",

    # Price MCP
    "get_price": "Price",
    "get_price_history": "Price",
    "get_symbol_information": "Price",
    "analyze_stock_symbol": "Price",
    "get_indicator": "Price",
    "get_price_by_group": "Price",
    "get_return_stock_vwap": "Price",
    "get_company_foreign_trade": "Price",
    "get_company_proprietary_trade": "Price",

    # Market MCP
    "get_index_impact": "Market MCP",
    "get_market_index": "Market MCP",
    "get_foreign_trade": "Market MCP",
    "get_current_market_liquidity": "Market MCP",
    "get_market_commentary": "Market MCP",
    "get_bank_interest_rate": "Market MCP",
    "industry_overview": "Market MCP",
    "get_top_stock": "Market MCP",

    # FS MCP
    "cashflow": "FS MCP",
    "income_statement": "FS MCP",
    "balance_sheet": "FS MCP",
    "get_vix_reports": "FS MCP",

    # News MCP
    "company_event": "News",
    "get_published_news": "News",
    "get_news_by_symbol": "News",
    "get_market_news": "News",
    "web_search_internet": "News",

    # VIX MCP
    "company_margin_at_vix": "VIX MCP",
    "vix_search": "VIX MCP",
    
    # TA MCP
    "showIndicator": "TA MCP",
}

DEFAULT_BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class ToolRegistry:
    def __init__(self, base_path: str = None):
        self.base_path = base_path or DEFAULT_BASE_PATH

    def find_group(self, tool_name: str, allowed_groups: list) -> str:
        group = TOOL_GROUP_MAP.get(tool_name)
        if group in allowed_groups:
            return group
        
        # Đặc biệt xử lý TA MCP vì nó có thể chia sẻ tool (ví dụ get_indicator nằm trong Price nhưng TA MCP cũng dùng)
        # hoặc showIndicator.
        if "TA MCP" in allowed_groups and tool_name in ["get_indicator", "showIndicator"]:
            return "TA MCP"
            
        return None
        
    def get_schemas_for_groups(self, groups: list) -> list:
        schemas = []
        schema_files = {
            "Company": "company_tools.json",
            "Price": "price_tools.json",
            "Market MCP": "market_tools.json",
            "FS MCP": "financial_statement_tools.json",
            "News": "news_tools.json",
            "VIX MCP": "vix_tools.json",
            "TA MCP": "technical_indicator_tools.json"
        }
        
        for group in groups:
            if group in schema_files:
                schema_path = os.path.join(self.base_path, "mcp", "schemas", schema_files[group])
                if os.path.exists(schema_path):
                    with open(schema_path, "r", encoding="utf-8") as f:
                        try:
                            group_schemas = json.load(f)
                            if isinstance(group_schemas, list):
                                schemas.extend(group_schemas)
                        except json.JSONDecodeError:
                            print(f"Failed to parse schema for group {group}")
        return schemas
