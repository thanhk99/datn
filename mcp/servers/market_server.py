import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

class MarketServer(BaseMCPServer):
    def call_tool(self, tool_name: str, args: dict) -> str:
        try:
            if tool_name == "get_index_impact":
                index = args.get("index", "VNINDEX")
                limit = args.get("limit", 10)
                query = f"""
                    WITH latest_org AS (
                        SELECT a.ORGANCODE, a.FREEFLOATRATE, a.OUTSTANDINGSHARE, a.TICKER
                        FROM (
                            SELECT scgo.*, row_number() over(PARTITION BY organcode ORDER BY FD DESC) AS rn
                            FROM CDC_COM_GET_ORGANIZATION scgo
                        ) a WHERE a.rn = 1
                    ),
                    latest_company_group AS ( 
                        SELECT CASE WHEN a.MARKETCAPFLIMIT != 0 THEN a.MARKETCAPFLIMIT ELSE 1 END AS MARKETCAPFLIMIT,
                               a.organcode, a.comgroupcode
                        FROM (
                            SELECT scgccgv.*, row_number() over(PARTITION BY organcode, comgroupcode ORDER BY FD desc) AS rn
                            FROM CDC_COM_GET_COMPANY_COMPANY_GROUP scgccgv 
                            WHERE upper(scgccgv.COMGROUPCODE) = upper(:index)
                        ) a WHERE a.rn=1
                    ),
                    index_contribution_params AS (
                        SELECT lo.ticker, lo.organcode, upper(lcg.COMGROUPCODE) as comgroupcode,
                               lo.OUTSTANDINGSHARE, lcg.MARKETCAPFLIMIT, lo.FREEFLOATRATE
                        FROM latest_org lo 
                        INNER JOIN latest_company_group lcg ON lo.ORGANCODE = lcg.ORGANCODE
                        WHERE lo.OUTSTANDINGSHARE != 0 AND lo.FREEFLOATRATE != 0
                    ),
                    realtime_price AS (
                        SELECT p.SYMBOL as ticker, p.CLOSE_PRICE as close_price, p.CHANGE_PERCENT as change_percent
                        FROM (
                            SELECT p.*, ROW_NUMBER() OVER (PARTITION BY SYMBOL ORDER BY FD DESC) as rn
                            FROM CDC_PUBLIC_STOCKINFOR p
                            WHERE TRADING_DATE = (SELECT MAX(TRADING_DATE) FROM CDC_PUBLIC_STOCKINFOR WHERE TRADING_DATE IS NOT NULL AND CLOSE_PRICE > 0)
                            AND p.CLOSE_PRICE > 0
                        ) p WHERE p.rn = 1
                    ),
                    macp_calc AS (
                        SELECT icp.ticker, rp.close_price, rp.change_percent,
                               (rp.close_price * icp.OUTSTANDINGSHARE * icp.MARKETCAPFLIMIT * icp.FREEFLOATRATE) as macp
                        FROM index_contribution_params icp
                        JOIN realtime_price rp ON icp.ticker = rp.ticker
                    ),
                    total_macp AS (
                        SELECT SUM(macp) as total_macp FROM macp_calc
                    )
                    SELECT mc.ticker, mc.close_price, mc.change_percent,
                           (mc.macp / NULLIF(tm.total_macp, 0)) as weight,
                           (mc.macp / NULLIF(tm.total_macp, 0)) * mc.change_percent as impact_points
                    FROM macp_calc mc CROSS JOIN total_macp tm
                    ORDER BY impact_points DESC FETCH FIRST :limit ROWS ONLY
                """
                df_pos = self.query_database(query, {"index": index, "limit": limit})
                
                query_neg = query.replace("ORDER BY impact_points DESC", "ORDER BY impact_points ASC")
                df_neg = self.query_database(query_neg, {"index": index, "limit": limit})
                
                if df_pos.empty:
                    return f"Index impact data not found for {index}"
                return f"Top Positive Contributors to {index}:\n{df_pos.to_markdown(index=False)}\n\nTop Negative Contributors to {index}:\n{df_neg.to_markdown(index=False)}"
                
            elif tool_name == "get_market_index" or tool_name == "get_current_market_liquidity":
                import requests
                markets = ["HOSE", "HNX", "UPCOM"]
                res_lines = []
                for m in markets:
                    try:
                        r = requests.get(f"https://price.vixs.vn/datafeed/indexsnaps/{m}", timeout=5).json()
                        if r.get("d") and len(r["d"]) > 0 and r["d"][0]:
                            data = r["d"][0]
                            # Identify proper index name based on market
                            idx_name = "VN-Index" if m == "HOSE" else m + "-Index"
                            idx_val = data.get("marketIndex", "0")
                            change = data.get("indexChange", "0")
                            pct_change = data.get("indexPercentChange", "0")
                            vol = float(data.get("totalVolume", 0)) / 1_000_000
                            val = float(data.get("totalValue", 0)) / 1_000_000_000
                            adv = data.get("advances", "0")
                            dec = data.get("declines", "0")
                            unc = data.get("noChange", "0")
                            
                            res_lines.append(f"**{idx_name}**: {idx_val} điểm ({change} | {pct_change}%)")
                            res_lines.append(f" - Thanh khoản: {val:,.2f} tỷ VNĐ ({vol:,.1f} tr CP)")
                            res_lines.append(f" - Độ rộng: {adv} Tăng | {dec} Giảm | {unc} Tham chiếu")
                    except Exception as e:
                        res_lines.append(f"Error fetching {m}: {str(e)}")
                return "Tổng quan Thị trường / Thanh khoản:\n" + "\n".join(res_lines)
            elif tool_name == "get_foreign_trade":
                query = """
                    SELECT TRADING_DATE, 
                           SUM(FOREIGN_BUY) as TOTAL_BUY, 
                           SUM(FOREIGN_SELL) as TOTAL_SELL,
                           SUM(FOREIGN_BUY) - SUM(FOREIGN_SELL) as NET_VOL
                    FROM CDC_PUBLIC_STOCKINFOR
                    WHERE TRADING_DATE >= (
                        SELECT MAX(TRADING_DATE) - 14 FROM CDC_PUBLIC_STOCKINFOR
                        WHERE TRADING_DATE IS NOT NULL AND CLOSE_PRICE > 0
                    )
                    AND CLOSE_PRICE > 0
                    GROUP BY TRADING_DATE
                    ORDER BY TRADING_DATE DESC
                    FETCH FIRST 10 ROWS ONLY
                """
                df = self.query_database(query)
                if df.empty:
                    return "Foreign trade history not found."
                df['TRADING_DATE'] = pd.to_datetime(df['trading_date']).dt.strftime('%d/%m/%Y')
                df = df.rename(columns={'trading_date': 'date', 'total_buy': 'buy', 'total_sell': 'sell', 'net_vol': 'net'})
                return "Lich su giao dich khoi ngoai toan thi truong:\n" + df[['TRADING_DATE','buy','sell','net']].to_markdown(index=False)
            elif tool_name == "get_market_commentary":
                return "Market commentary for today (Not mapped to DB yet)"
            elif tool_name == "get_bank_interest_rate":
                return "Bank interest rates by term (Not mapped to DB yet)"
            elif tool_name == "industry_overview":
                # ICB_INDUSTRY table is empty — use financial ratio by industry from org table
                query = """
                    SELECT COMGROUPCODE as "nganh", COUNT(DISTINCT ORGANCODE) as "so_ma"
                    FROM CDC_COM_GET_COMPANY_COMPANY_GROUP
                    WHERE FD = (SELECT MAX(FD) FROM CDC_COM_GET_COMPANY_COMPANY_GROUP)
                    GROUP BY COMGROUPCODE
                    ORDER BY so_ma DESC FETCH FIRST 20 ROWS ONLY
                """
                df = self.query_database(query)
                if df.empty:
                    return "Industry overview: Du lieu nganh chua co san. Vui long hoi ve chi so cu the."
                return "Danh sach nganh:\n" + df.to_markdown(index=False)
            elif tool_name == "get_top_stock":
                # Filter by latest trading date + STOCK_TYPE=1 (equity only, not derivatives/bonds)
                filter_type = args.get("filter", "gainers")
                limit = args.get("limit", 20)

                latest_date_q = "SELECT MAX(TRADING_DATE) as MAXDT FROM CDC_PUBLIC_STOCKINFOR WHERE TRADING_DATE IS NOT NULL AND CLOSE_PRICE > 0 AND STOCK_TYPE = 1"
                df_dt = self.query_database(latest_date_q)
                if df_dt.empty or df_dt.iloc[0]['maxdt'] is None:
                    return "Top stocks not found: cannot determine latest trading date."

                latest_date = df_dt.iloc[0]['maxdt']
                order_by = "CHANGE_PERCENT DESC" if filter_type != "losers" else "CHANGE_PERCENT ASC"
                query = f"""
                    SELECT SYMBOL, CLOSE_PRICE as "close", CHANGE_PERCENT as "pct_change",
                           TOTAL_TRADING_VALUE as "value",
                           FOREIGN_BUY as "f_buy", FOREIGN_SELL as "f_sell"
                    FROM CDC_PUBLIC_STOCKINFOR
                    WHERE TRADING_DATE = TO_DATE('{latest_date.strftime('%Y-%m-%d')}','YYYY-MM-DD')
                      AND CLOSE_PRICE > 0 AND STOCK_TYPE = 1
                    ORDER BY {order_by} NULLS LAST
                    FETCH FIRST :limit ROWS ONLY
                """
                df = self.query_database(query, {"limit": limit})
                if df.empty:
                    return "Top stocks not found."
                df['close'] = df['close'].apply(lambda x: f"{int(x):,}")
                return f"Top stocks by gain on {latest_date.strftime('%d/%m/%Y')}:\n" + df.to_markdown(index=False)
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Database Query Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    import pandas as pd
    server = MarketServer()
    server.run()
