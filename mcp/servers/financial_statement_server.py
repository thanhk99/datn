import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

LENGTH_MAP = {
    1: "Quý 1",
    2: "Quý 2",
    3: "Quý 3",
    4: "Quý 4",
    5: "Cả năm",
    6: "6 Tháng",
    9: "9 Tháng"
}

PERIOD_REVERSE_MAP = {
    "q1": 1, "quy 1": 1, "quý 1": 1, "1": 1,
    "q2": 2, "quy 2": 2, "quý 2": 2, "2": 2,
    "q3": 3, "quy 3": 3, "quý 3": 3, "3": 3,
    "q4": 4, "quy 4": 4, "quý 4": 4, "4": 4,
    "fy": 5, "ca nam": 5, "cả năm": 5, "year": 5, "5": 5,
    "6m": 6, "6 thang": 6, "6 tháng": 6, "6": 6,
    "9m": 9, "9 thang": 9, "9 tháng": 9, "9": 9
}

def format_currency(val):
    try:
        if pd.isna(val) or val is None or val == "":
            return "-"
        f_val = float(val)
        if f_val == 0:
            return "0"
        return f"{int(f_val):,} VND"
    except Exception:
        return str(val)

class FSServer(BaseMCPServer):
    def call_tool(self, tool_name: str, args: dict) -> str:
        symbol = str(args.get("symbol", "")).upper().strip()
        year = args.get("year")
        period = args.get("period") or args.get("quarter")

        # Parse year if provided as string
        if year is not None:
            try:
                year = int(year)
            except (ValueError, TypeError):
                year = None

        # Parse period if provided
        length_val = None
        if period is not None:
            norm_period = str(period).lower().strip()
            length_val = PERIOD_REVERSE_MAP.get(norm_period)

        params = {"symbol": symbol}
        where_clauses = ["TICKER = :symbol"]
        if year:
            where_clauses.append("YEARREPORT = :year")
            params["year"] = year
        if length_val:
            where_clauses.append("LENGTHREPORT = :length_val")
            params["length_val"] = length_val

        where_sql = " AND ".join(where_clauses)

        try:
            if tool_name == "income_statement":
                query = f"""
                    SELECT TICKER, YEARREPORT, LENGTHREPORT,
                           MAX(ISA3) AS "Doanh thu thuần",
                           MAX(ISA5) AS "Lợi nhuận gộp",
                           MAX(ISA16) AS "Lợi nhuận trước thuế",
                           MAX(ISA20) AS "Lợi nhuận sau thuế",
                           MAX(ISA1) AS "Tổng doanh thu",
                           MAX(ISA4) AS "Giá vốn hàng bán"
                    FROM CDC_FIN_GET_INCOME_STATEMENT
                    WHERE {where_sql}
                    GROUP BY TICKER, YEARREPORT, LENGTHREPORT
                    ORDER BY YEARREPORT DESC, LENGTHREPORT DESC
                    FETCH FIRST 10 ROWS ONLY
                """
                df = self.query_database(query, params)
                if df.empty:
                    msg_year = f" năm {year}" if year else ""
                    return f"Không tìm thấy Báo cáo kết quả kinh doanh (Income Statement) cho mã {symbol}{msg_year}."
                
                df["Kỳ báo cáo"] = df["lengthreport"].map(LENGTH_MAP).fillna(df["lengthreport"].astype(str))
                df = df.rename(columns={"yearreport": "Năm", "ticker": "Mã CK"})
                
                num_cols = ["Doanh thu thuần", "Lợi nhuận gộp", "Lợi nhuận trước thuế", "Lợi nhuận sau thuế", "Tổng doanh thu", "Giá vốn hàng bán"]
                for col in num_cols:
                    if col in df.columns:
                        df[col] = df[col].apply(format_currency)
                
                display_cols = ["Mã CK", "Năm", "Kỳ báo cáo"] + [c for c in num_cols if c in df.columns]
                return f"Báo cáo kết quả kinh doanh cho {symbol}:\n" + df[display_cols].to_markdown(index=False)

            elif tool_name == "balance_sheet":
                query = f"""
                    SELECT TICKER, YEARREPORT, LENGTHREPORT,
                           MAX(BSA53) AS "Tổng tài sản",
                           MAX(BSA1) AS "Tài sản ngắn hạn",
                           MAX(BSA23) AS "Tài sản dài hạn",
                           MAX(BSA54) AS "Nợ phải trả",
                           MAX(BSA55) AS "Nợ ngắn hạn",
                           MAX(BSA70) AS "Nợ dài hạn",
                           MAX(BSA79) AS "Vốn chủ sở hữu"
                    FROM CDC_FIN_GET_BALANCE_SHEET
                    WHERE {where_sql}
                    GROUP BY TICKER, YEARREPORT, LENGTHREPORT
                    ORDER BY YEARREPORT DESC, LENGTHREPORT DESC
                    FETCH FIRST 10 ROWS ONLY
                """
                df = self.query_database(query, params)
                if df.empty:
                    msg_year = f" năm {year}" if year else ""
                    return f"Không tìm thấy Bảng cân đối kế toán (Balance Sheet) cho mã {symbol}{msg_year}."
                
                df["Kỳ báo cáo"] = df["lengthreport"].map(LENGTH_MAP).fillna(df["lengthreport"].astype(str))
                df = df.rename(columns={"yearreport": "Năm", "ticker": "Mã CK"})
                
                num_cols = ["Tổng tài sản", "Tài sản ngắn hạn", "Tài sản dài hạn", "Nợ phải trả", "Nợ ngắn hạn", "Nợ dài hạn", "Vốn chủ sở hữu"]
                for col in num_cols:
                    if col in df.columns:
                        df[col] = df[col].apply(format_currency)
                
                display_cols = ["Mã CK", "Năm", "Kỳ báo cáo"] + [c for c in num_cols if c in df.columns]
                return f"Bảng cân đối kế toán cho {symbol}:\n" + df[display_cols].to_markdown(index=False)

            elif tool_name == "cashflow":
                query = f"""
                    SELECT TICKER, YEARREPORT, LENGTHREPORT,
                           MAX(CFA18) AS "Lưu chuyển tiền thuần từ HĐKD",
                           MAX(CFA26) AS "Lưu chuyển tiền thuần từ HĐĐT",
                           MAX(CFA34) AS "Lưu chuyển tiền thuần từ HĐTC",
                           MAX(CFA35) AS "Lưu chuyển tiền thuần trong kỳ",
                           MAX(CFA36) AS "Tiền đầu kỳ",
                           MAX(CFA38) AS "Tiền cuối kỳ"
                    FROM CDC_FIN_GET_CASHFLOW
                    WHERE {where_sql}
                    GROUP BY TICKER, YEARREPORT, LENGTHREPORT
                    ORDER BY YEARREPORT DESC, LENGTHREPORT DESC
                    FETCH FIRST 10 ROWS ONLY
                """
                df = self.query_database(query, params)
                if df.empty:
                    msg_year = f" năm {year}" if year else ""
                    return f"Không tìm thấy Báo cáo lưu chuyển tiền tệ (Cashflow) cho mã {symbol}{msg_year}."
                
                df["Kỳ báo cáo"] = df["lengthreport"].map(LENGTH_MAP).fillna(df["lengthreport"].astype(str))
                df = df.rename(columns={"yearreport": "Năm", "ticker": "Mã CK"})
                
                num_cols = ["Lưu chuyển tiền thuần từ HĐKD", "Lưu chuyển tiền thuần từ HĐĐT", "Lưu chuyển tiền thuần từ HĐTC", "Lưu chuyển tiền thuần trong kỳ", "Tiền đầu kỳ", "Tiền cuối kỳ"]
                for col in num_cols:
                    if col in df.columns:
                        df[col] = df[col].apply(format_currency)
                
                display_cols = ["Mã CK", "Năm", "Kỳ báo cáo"] + [c for c in num_cols if c in df.columns]
                return f"Báo cáo lưu chuyển tiền tệ cho {symbol}:\n" + df[display_cols].to_markdown(index=False)

            elif tool_name == "get_vix_reports":
                return f"VIX Reports: Financial statements and Annual reports for {symbol} (Not mapped to DB yet)"
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Database Query Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    server = FSServer()
    server.run()

