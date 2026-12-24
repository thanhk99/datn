import sys
import json
import traceback
import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

class BaseMCPServer:
    def __init__(self):
        self.db_url = os.getenv("DATABASE_URL")
        if self.db_url:
            try:
                self.engine = create_engine(self.db_url, connect_args={"tcp_connect_timeout": 2.0})
            except Exception:
                self.engine = None
        else:
            self.engine = None

    def query_database(self, query: str, params: dict = None) -> pd.DataFrame:
        if not self.engine:
            raise Exception("DATABASE_URL is not set or unreachable")
        with self.engine.connect() as conn:
            conn.execute(text("ALTER SESSION SET CURRENT_SCHEMA = LDZ_CKH_OWNER"))
            return pd.read_sql(text(query), conn, params=params)

    def run(self):
        """Vòng lặp đọc stdin, dispatch tool, ghi stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line: continue
            
            try:
                req = json.loads(line)
                method = req.get("method")
                if method != "tools/call":
                    self._send_error(req.get("id"), -32601, f"Method not found: {method}")
                    continue
                    
                tool_name = req["params"]["name"]
                args = req["params"]["arguments"]
                
                try:
                    result = self.call_tool(tool_name, args)
                    self._send_success(req.get("id"), result)
                except Exception as e:
                    self._send_error(req.get("id"), -32000, f"Tool execution error: {str(e)}\n{traceback.format_exc()}")
            except json.JSONDecodeError:
                self._send_error(None, -32700, "Parse error")
            except Exception as e:
                self._send_error(None, -32603, f"Internal error: {str(e)}")
                
    def _send_success(self, req_id, result):
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": result}
        }) + "\n")
        sys.stdout.flush()
        
    def _send_error(self, req_id, code, message):
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message}
        }) + "\n")
        sys.stdout.flush()
    
    def call_tool(self, tool_name: str, args: dict) -> str:
        raise NotImplementedError("Subclasses must implement call_tool")
