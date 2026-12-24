import os
import sys
import requests
import pandas as pd

# Adjust path to import from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

class CompanyServer(BaseMCPServer):
    def call_tool(self, tool_name: str, args: dict) -> str:
        symbol = args.get("symbol")
        
        try:
            if tool_name == "get_stock_exchange":
                query = "SELECT TICKER, FLOOR_CODE, COM_GROUP_CODE FROM CDC_PUBLIC_STOCKINFOR WHERE TICKER = :symbol"
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Exchange info for {symbol} not found."
                return f"Exchange for {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "get_company_board_members":
                query = """
                    SELECT FULL_NAME as "name", POSITION_NAME as "position",
                           TO_CHAR(PUBLIC_DATE, 'DD/MM/YYYY') as "date",
                           QUANTITY as "shares", ROUND(PERCENTAGE*100,2) as "pct_owned"
                    FROM API_FIIN_BOARD_OF_DIRECTOR
                    WHERE ORGAN_CODE = :symbol
                      AND (APPOINTMENT_STATUS_CODE IS NULL OR APPOINTMENT_STATUS_CODE != 'RESIGNED')
                    FETCH FIRST 20 ROWS ONLY
                """
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Board members for {symbol} not found."
                return f"Board members for {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "get_company_info":
                query = "SELECT TICKER, ORGAN_NAME, ADDRESS, TELEPHONE, WEBSITE, FOUNDING_DATE FROM API_FIIN_COMPANY_INFORMATION WHERE TICKER = :symbol FETCH FIRST 1 ROWS ONLY"
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Company Info for {symbol} not found."
                return f"Company Info for {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "get_sub_company":
                query = "SELECT TICKER, SUB_COMPANY_NAME, OWNERSHIP_RATIO FROM SUB_COMPANY_INFORMATION WHERE TICKER = :symbol"
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Sub companies for {symbol} not found."
                return f"Sub companies for {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "get_shareholders_summary":
                # CDC_COM_GET_CORPORATE_SHAREHOLDER has 199K rows
                # masterorgancode = org holder, slaveorgancode = target company
                query = """
                    SELECT MASTERORGANCODE as "to chuc co dong", 
                           QUANTITY as "so co phan",
                           ROUND(PERCENTAGE * 100, 4) as "ty le %",
                           TO_CHAR(TO_DATE('19700101','YYYYMMDD') + PUBLICDATE/86400000, 'DD/MM/YYYY') as "ngay cong bo"
                    FROM CDC_COM_GET_CORPORATE_SHAREHOLDER
                    WHERE SLAVEORGANCODE = :symbol
                    ORDER BY QUANTITY DESC NULLS LAST
                    FETCH FIRST 10 ROWS ONLY
                """
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    # Fallback: individual shareholders
                    query2 = """
                        SELECT PERSONID as "ma nguoi",
                               QUANTITY as "so co phan",
                               ROUND(PERCENTAGE * 100, 4) as "ty le %"
                        FROM CDC_COM_GET_INDIVIDUAL_SHAREHOLDER
                        WHERE ORGANCODE = :symbol
                        ORDER BY QUANTITY DESC NULLS LAST
                        FETCH FIRST 10 ROWS ONLY
                    """
                    df = self.query_database(query2, {"symbol": symbol})
                    if df.empty:
                        return f"Shareholders for {symbol} not found."
                return f"Co dong lon cua {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "get_company_business":
                return self.call_tool("financial_ratio", args)

            elif tool_name == "get_securities_company":
                # General info about stock
                query = "SELECT TICKER, ORGAN_NAME, BUSINESS_SUMMARY FROM COMPANY_PROFILES WHERE TICKER = :symbol"
                df = self.query_database(query, {"symbol": symbol})
                if df.empty:
                    return f"Securities company info for {symbol} not found."
                return f"Securities company info for {symbol}:\n" + df.to_markdown(index=False)

            elif tool_name == "financial_ratio":
                query_ttm = "SELECT TICKER, YEARREPORT, LENGTHREPORT AS QUARTER, RTQ12 AS ROE, RTQ14 AS ROA, RTQ25 AS GROSS_MARGIN, RTQ29 AS NET_MARGIN, RTQ11 AS LIABILITIES_OVER_ASSETS, RTQ10 AS LIABILITIES_OVER_EQUITY, RTQ3 AS CURRENT_RATIO, RTQ2 AS QUICK_RATIO FROM CDC_RAT_GET_RATIO_TTM WHERE TICKER = :symbol ORDER BY YEARREPORT DESC, TRADINGDATE DESC NULLS LAST FETCH FIRST 1 ROWS ONLY"
                query_daily = "SELECT TICKER, YEARREPORT, LENGTHREPORT AS QUARTER, RTD21 AS PE, RTD25 AS PB, RTD14 AS EPS, RTD7 AS BVPS, RTD42 AS EBITDA, RTD13 AS FCF, RTD11 AS MARKETCAP, RTD55 AS FREEFLOAT FROM CDC_RAT_GET_RATIO_TTM_DAILY WHERE TICKER = :symbol ORDER BY YEARREPORT DESC, TRADINGDATE DESC NULLS LAST FETCH FIRST 1 ROWS ONLY"
                df_ttm = self.query_database(query_ttm, {"symbol": symbol})
                df_daily = self.query_database(query_daily, {"symbol": symbol})
                
                if df_ttm.empty and df_daily.empty:
                    return f"Financial ratio for {symbol} not found."
                
                if df_ttm.empty:
                    return f"Financial ratio for {symbol}:\n" + df_daily.to_markdown(index=False)
                if df_daily.empty:
                    return f"Financial ratio for {symbol}:\n" + df_ttm.to_markdown(index=False)
                    
                df_merged = pd.merge(df_ttm, df_daily, on=["ticker", "yearreport", "quarter"], how="outer")
                return f"Financial ratio for {symbol}:\n" + df_merged.to_markdown(index=False)

            elif tool_name == "get_company_information_and_business":
                info = self.call_tool("get_company_info", args)
                biz = self.call_tool("get_company_business", args)
                return f"{info}\n--------------------\n{biz}"

            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Database Query Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    import pandas as pd
    server = CompanyServer()
    server.run()
