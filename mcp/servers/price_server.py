import os
import sys
import pandas as pd
import requests
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

class PriceServer(BaseMCPServer):
    def call_tool(self, tool_name: str, args: dict) -> str:
        symbol = args.get("symbol")
        
        # Tự động gán ngày mặc định nếu LLM không truyền vào (agent không parse được ngày)
        end_date = args.get("end_date")
        if not end_date:
            end_date = datetime.today().strftime('%Y-%m-%d')
            
        start_date = args.get("start_date")
        if not start_date:
            # Mặc định lấy dữ liệu 30 ngày gần nhất nếu không chỉ định
            start_date = (datetime.today() - timedelta(days=30)).strftime('%Y-%m-%d')
            
        try:
            if tool_name == "get_price":
                query = """
                    SELECT /*+ INDEX_DESC(c CDC_PUBLIC_STOCKINFOR_UIDX) */
                           TRADING_DATE as "date", CLOSE_PRICE as "close", 
                           OPEN_PRICE as "open", HIGH_PRICE as "high", LOW_PRICE as "low",
                           TOTAL_TRADING_VALUE as "volume", CHANGE_PERCENT as "pct_change",
                           REFERENCE_PRICE as "ref", CEILING as "ceiling", FLOOR_PRICE as "floor",
                           FOREIGN_BUY as "foreign_buy", FOREIGN_SELL as "foreign_sell"
                    FROM CDC_PUBLIC_STOCKINFOR c
                    WHERE SYMBOL = :symbol AND TRADING_DATE IS NOT NULL
                      AND CLOSE_PRICE > 0
                      AND ROWNUM = 1
                """
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"No price data found for {symbol}"
                row = df.iloc[0]
                date_str = pd.to_datetime(row['date']).strftime('%d/%m/%Y')
                close = f"{int(row['close']):,}"
                change_pct = row['pct_change']
                change_class = "up" if change_pct > 0 else ("down" if change_pct < 0 else "neutral")
                
                lines = [f"Price for {symbol} on {date_str}:"]
                lines.append(f"- Close: <em class=\"{change_class}\">{close} VND</em> (<em class=\"{change_class}\">{change_pct:+.2f}%</em>)")
                if row.get('ref'): lines.append(f"- Reference: {int(row['ref']):,} VND")
                if row.get('open'): lines.append(f"- Open: {int(row['open']):,} VND")
                if row.get('high'): lines.append(f"- High: {int(row['high']):,} VND")
                if row.get('low'): lines.append(f"- Low: {int(row['low']):,} VND")
                if row.get('ceiling'): lines.append(f"- Ceiling: {int(row['ceiling']):,} VND")
                if row.get('floor'): lines.append(f"- Floor: {int(row['floor']):,} VND")
                if row.get('volume'): lines.append(f"- Volume: {int(row['volume']):,}")
                if row.get('foreign_buy') or row.get('foreign_sell'):
                    fb = int(row.get('foreign_buy', 0))
                    fs = int(row.get('foreign_sell', 0))
                    lines.append(f"- Foreign Buy: {fb:,} | Sell: {fs:,} | Net: {fb-fs:,}")
                return "\n".join(lines)
                
            elif tool_name == "get_price_history":
                
                # Format dates from YYYY-MM-DD to DD/MM/YYYY for the API
                try:
                    from_date_str = datetime.strptime(start_date, '%Y-%m-%d').strftime('%d/%m/%Y')
                    to_date_str = datetime.strptime(end_date, '%Y-%m-%d').strftime('%d/%m/%Y')
                except ValueError:
                    from_date_str = start_date
                    to_date_str = end_date
                
                url = "https://price.vixs.vn/fiin/Price/GetHistory"
                params = {
                    "symbol": symbol,
                    "fromDate": from_date_str,
                    "toDate": to_date_str,
                    "limitRow": 100,
                    "nextIndex": 0
                }
                
                response = requests.get(url, params=params)
                if response.status_code == 200:
                    res_json = response.json()
                    if res_json.get("s") == "ok" and "d" in res_json and "d" in res_json["d"]:
                        items = res_json["d"]["d"]
                        if not items:
                            return f"No historical price data found for {symbol} between {start_date} and {end_date}"
                        
                        df = pd.DataFrame(items)
                        df = df.rename(columns={
                            "tradingdate": "date",
                            "preopenprice": "open",
                            "prehighprice": "high",
                            "prelowprice": "low",
                            "precloseprice": "close"
                        })
                        cols_to_keep = ["date", "open", "high", "low", "close", "volume"]
                        available_cols = [c for c in cols_to_keep if c in df.columns]
                        df = df[available_cols]
                        
                        # Sort by date ascending
                        df['date_parsed'] = pd.to_datetime(df['date'], format='%d/%m/%Y')
                        df = df.sort_values('date_parsed', ascending=True).drop(columns=['date_parsed'])
                        
                        return f"Price history for {symbol}:\n" + df.to_markdown(index=False)
                    return f"API returned no data or error for {symbol}"
                else:
                    return f"API request failed with status {response.status_code}"
                
            elif tool_name == "get_symbol_information":
                # Lấy thông tin cơ bản
                query = """
                    SELECT TICKER as "symbol", RTD21 as "pe", RTD14 as "eps", RTD11 as "market_cap", RTD51 as "dividend_yield"
                    FROM CDC_RAT_GET_RATIO_TTM_DAILY 
                    WHERE TICKER = :symbol
                    ORDER BY YEARREPORT DESC, TRADINGDATE DESC NULLS LAST 
                    FETCH FIRST 1 ROWS ONLY
                """
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"No information found for {symbol}"
                return f"Information for {symbol}:\n" + df.to_markdown(index=False)
                
            elif tool_name == "get_indicator" or tool_name == "analyze_stock_symbol":
                # Fetch history up to end_date to calculate TA
                end_date_dt = datetime.strptime(end_date, '%Y-%m-%d')
                start_date_dt = end_date_dt - timedelta(days=365)
                from_date_str = start_date_dt.strftime('%d/%m/%Y')
                to_date_str = end_date_dt.strftime('%d/%m/%Y')
                
                url = "https://price.vixs.vn/fiin/Price/GetHistory"
                params = {"symbol": symbol, "fromDate": from_date_str, "toDate": to_date_str, "limitRow": 1000, "nextIndex": 0}
                try:
                    response = requests.get(url, params=params, timeout=5)
                    if response.status_code != 200 or response.json().get("s") != "ok":
                        return f"[Cảnh báo] API request failed to get history for TA. Status: {response.status_code}"
                except requests.exceptions.RequestException as e:
                    return f"[Cảnh báo] Lỗi kết nối tới VIX API (Timeout/Network): {str(e)}"
                
                items = response.json()["d"]["d"]
                if not items:
                    return f"No price data to calculate indicators for {symbol}"
                    
                df_ta = pd.DataFrame(items)
                df_ta['date_parsed'] = pd.to_datetime(df_ta['tradingdate'], format='%d/%m/%Y')
                df_ta = df_ta.sort_values('date_parsed', ascending=True).reset_index(drop=True)
                # Scale price by 1000 to match standard VND
                close_prices = df_ta['precloseprice'].astype(float) * 1000
                
                # RSI 14
                delta = close_prices.diff()
                up, down = delta.copy(), delta.copy()
                up[up < 0] = 0
                down[down > 0] = 0
                roll_up1 = up.ewm(alpha=1/14, adjust=False).mean()
                roll_down1 = down.abs().ewm(alpha=1/14, adjust=False).mean()
                RS1 = roll_up1 / roll_down1
                df_ta['RSI'] = 100.0 - (100.0 / (1.0 + RS1))
                
                # MACD
                exp1 = close_prices.ewm(span=12, adjust=False).mean()
                exp2 = close_prices.ewm(span=26, adjust=False).mean()
                df_ta['MACD'] = exp1 - exp2
                df_ta['Signal'] = df_ta['MACD'].ewm(span=9, adjust=False).mean()
                df_ta['Hist'] = df_ta['MACD'] - df_ta['Signal']
                
                latest = df_ta.iloc[-1]
                
                if tool_name == "get_indicator":
                    indicator = args.get("indicator", "RSI")
                    if indicator == "RSI":
                        return f"RSI(14) for {symbol} on {latest['tradingdate']}: {latest['RSI']:.2f}"
                    else:
                        return f"MACD for {symbol} on {latest['tradingdate']}: MACD={latest['MACD']:.2f}, Signal={latest['Signal']:.2f}, Histogram={latest['Hist']:.2f}"
                
                if tool_name == "analyze_stock_symbol":
                    # For analyze, combine TA with basic info
                    return (f"Technical Analysis for {symbol} on {latest['tradingdate']}:\n"
                            f"- Close Price: {latest['precloseprice']}\n"
                            f"- RSI (14 days): {latest['RSI']:.2f}\n"
                            f"- MACD: {latest['MACD']:.2f} (Signal: {latest['Signal']:.2f}, Hist: {latest['Hist']:.2f})\n"
                            f"- Volume: {latest['volume']}")
                            
            elif tool_name == "get_price_by_group":
                group_id = args.get("group_id", "VN30")
                query = """
                    SELECT SYMBOL, "close", "volume", "pct_change"
                    FROM (
                        SELECT p.SYMBOL, p.CLOSE_PRICE as "close", p.TOTAL_TRADING_VALUE as "volume", p.CHANGE_PERCENT as "pct_change",
                               ROW_NUMBER() OVER (PARTITION BY p.SYMBOL ORDER BY p.FD DESC) as rn
                        FROM CDC_PUBLIC_STOCKINFOR p
                        JOIN CDC_COM_GET_COMPANY_COMPANY_GROUP g ON p.SYMBOL = g.ORGANCODE
                        WHERE g.COMGROUPCODE = :group_id 
                          AND p.TRADING_DATE = (SELECT MAX(TRADING_DATE) FROM CDC_PUBLIC_STOCKINFOR WHERE TRADING_DATE IS NOT NULL)
                    )
                    WHERE rn = 1
                    ORDER BY "volume" DESC NULLS LAST 
                    FETCH FIRST 30 ROWS ONLY
                """
                df = self.query_database(query, {"group_id": group_id})
                if df.empty:
                    return f"No price data found for group {group_id}"
                return f"Prices for group {group_id}:\n" + df.to_markdown(index=False)
                
            elif tool_name == "get_return_stock_vwap":
                query = """
                    SELECT TICKER, PERCENTPRICECHANGE1WEEK, PERCENTPRICECHANGE1MONTH, PERCENTPRICECHANGE3MONTH, PERCENTPRICECHANGE1YEAR, AVERAGEPRICE1MONTH
                    FROM CDC_RAT_GET_RETURN_STOCK
                    WHERE TICKER = :symbol
                    ORDER BY TRADINGDATE DESC FETCH FIRST 1 ROWS ONLY
                """
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"No Return/VWAP data found for {symbol}"
                return f"Return & VWAP for {symbol}:\n" + df.to_markdown(index=False)
                
            elif tool_name == "get_company_foreign_trade":
                query = """
                    SELECT TRADING_DATE as "date", MAX(FOREIGN_BUY) as "buy_vol", MAX(FOREIGN_SELL) as "sell_vol", (MAX(FOREIGN_BUY) - MAX(FOREIGN_SELL)) as "net_vol"
                    FROM CDC_PUBLIC_STOCKINFOR
                    WHERE SYMBOL = :symbol AND TRADING_DATE >= TO_DATE(:start_date, 'YYYY-MM-DD') AND TRADING_DATE <= TO_DATE(:end_date, 'YYYY-MM-DD')
                    AND TRADING_DATE IS NOT NULL
                    GROUP BY TRADING_DATE
                    ORDER BY TRADING_DATE ASC
                """
                df = self.query_database(query, {"symbol": symbol, "start_date": start_date, "end_date": end_date})
                if df.empty:
                    return f"No foreign trade data found for {symbol}"
                # Format dates nicely
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%d/%m/%Y')
                return f"Foreign trade for {symbol}:\n" + df.to_markdown(index=False)
                
            elif tool_name == "get_company_proprietary_trade":
                return f"Proprietary trade for {symbol} not mapped to DB yet. Please use API."
                
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Database Query Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    server = PriceServer()
    server.run()
