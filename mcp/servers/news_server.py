import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

class NewsServer(BaseMCPServer):
    def call_tool(self, tool_name: str, args: dict) -> str:
        symbol = args.get("symbol")
        try:
            if tool_name == "company_event":
                query = "SELECT EVENTTITLE, PUBLICDATE, RECORDDATE, EXRIGHTDATE, ISSUEDATE FROM CDC_CORP_ACT_GET_EVENT WHERE ORGANCODE = :symbol OR EVENTTITLE LIKE '%' || :symbol || '%' ORDER BY PUBLICDATE DESC FETCH FIRST 10 ROWS ONLY"
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Events for {symbol} not found."
                # Convert Unix ms timestamps to readable dates
                for col in ["publicdate", "recorddate", "exrightdate", "issuedate"]:
                    if col in df.columns:
                        def ts_to_date(v):
                            try:
                                ms = int(v)
                                if ms <= 0 or ms > 4102444800000:
                                    return "-"
                                return pd.to_datetime(ms, unit='ms').strftime('%d/%m/%Y')
                            except:
                                return "-"
                        df[col] = df[col].apply(ts_to_date)
                return f"Events for {symbol}:\n" + df.to_markdown(index=False)
            elif tool_name == "get_published_news" or tool_name == "get_news_by_symbol":
                import sys
                rag_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "rag"))
                if rag_path not in sys.path and os.path.exists(rag_path):
                    sys.path.append(rag_path)
                elif r"c:\private\rag" not in sys.path:
                    sys.path.append(r"c:\private\rag")
                from retriever_v3 import FinancialRetrieverV3
                
                try:
                    retriever = FinancialRetrieverV3(collection_name="financial_news_v3")
                    # Dùng query do LLM truyền vào, nếu không có thì dùng mặc định
                    q = args.get("query")
                    if not q:
                        q = f"Tin tức quan trọng mới nhất về doanh nghiệp {symbol}"
                    
                    results = retriever.retrieve(query=q, symbols=[symbol], top_k=5)
                    
                    if not results:
                        return f"Published news for {symbol} not found in RAG system."
                        
                    res_lines = [f"Bài viết liên quan đến {symbol} từ RAG:"]
                    for i, r in enumerate(results, 1):
                        res_lines.append(f"{i}. [{r.get('title', 'No Title')}]({r.get('url', '#')})")
                        res_lines.append(f"   Score: {r.get('score', 0):.4f}")
                        res_lines.append(f"   Trích dẫn: {r.get('content', '')[:300]}...")
                    return "\n".join(res_lines)
                except Exception as e:
                    return f"Lỗi truy xuất RAG: {e}"
            elif tool_name == "get_market_news":
                q = args.get("query", "")
                if not q:
                    return "Vui lòng cung cấp từ khóa tìm kiếm cho thị trường."
                
                try:
                    import sys
                    rag_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "rag"))
                    if rag_path not in sys.path and os.path.exists(rag_path):
                        sys.path.append(rag_path)
                    elif "c:\\private\\rag" not in sys.path:
                        sys.path.append("c:\\private\\rag")
                    from retriever_v3 import FinancialRetrieverV3
                    
                    retriever = FinancialRetrieverV3(collection_name="financial_news_v3")
                    results = retriever.retrieve(query=q, top_k=5)
                    
                    if not results:
                        return f"Không tìm thấy tin tức thị trường chung về '{q}' trong RAG."
                        
                    res_lines = [f"Tin tức thị trường liên quan đến '{q}' (từ RAG):"]
                    for i, r in enumerate(results, 1):
                        res_lines.append(f"{i}. [{r.get('title', 'No Title')}]({r.get('url', '#')})")
                        res_lines.append(f"   Score: {r.get('score', 0):.4f}")
                        res_lines.append(f"   Trích dẫn: {r.get('content', '')[:300]}...")
                    return "\n".join(res_lines)
                except Exception as e:
                    return f"Lỗi truy xuất RAG cho tin thị trường: {e}"
            elif tool_name == "web_search_internet":
                q = args.get("query", "")
                try:
                    from data_collector.search_engines import unified_search
                    results = unified_search(q, max_results=4, prefer_news=True)
                    if not results:
                        return "Không tìm thấy thông tin trên mạng."
                    res_lines = [f"Kết quả Web Search cho '{q}':"]
                    for i, r in enumerate(results, 1):
                        date_str = f" (Ngày: {r.date})" if r.date else ""
                        source_str = f" - Nguồn: {r.source}" if r.source else ""
                        res_lines.append(f"{i}. [{r.title}]({r.link}){date_str}{source_str}")
                        res_lines.append(f"   {r.snippet}")
                    return "\n".join(res_lines)
                except Exception as e:
                    return f"Lỗi Web Search: {e}"
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Database Query Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    import pandas as pd
    server = NewsServer()
    server.run()
