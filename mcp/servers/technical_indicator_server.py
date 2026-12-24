import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer
from servers.news_server import NewsServer

class TAServer(BaseMCPServer):
    def __init__(self):
        # TA MCP can re-use logic from News or just handle its own specific
        self.news_server = NewsServer()
        
    def call_tool(self, tool_name: str, args: dict) -> str:
        try:
            if tool_name in ["company_event", "get_news_by_symbol", "get_published_news", "get_market_news"]:
                return self.news_server.call_tool(tool_name, args)
            elif tool_name == "showIndicator":
                # Delegate to PriceServer for real TA logic
                from servers.price_server import PriceServer
                price_server = PriceServer()
                symbol = args.get("symbol")
                return price_server.call_tool("analyze_stock_symbol", {"symbol": symbol, "end_date": "2026-08-20"})
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"API Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    server = TAServer()
    server.run()
