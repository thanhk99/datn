import subprocess
import json
from threading import Lock

class MCPProcess:
    """Khởi động và giao tiếp với MCP server qua stdin/stdout (stdio transport)."""
    
    def __init__(self, server_script: str):
        import os
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        
        self.process = subprocess.Popen(
            ["python", server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env
        )
        self._lock = Lock()
    
    def call(self, tool_name: str, arguments: dict) -> str:
        """Gửi JSON-RPC request, nhận response."""
        with self._lock:
            request = json.dumps({
                "jsonrpc": "2.0", 
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments}
            })
            try:
                self.process.stdin.write(request + "\n")
                self.process.stdin.flush()
            except OSError as e:
                err = self.process.stderr.read() if self.process.stderr else ""
                return f"Error: MCP server process died/OSError while writing to stdin. {e}. Stderr: {err}"
            
            raw = self.process.stdout.readline()
            if not raw:
                err = self.process.stderr.read()
                return f"Error: MCP server failed to respond. {err}"
                
            try:
                resp = json.loads(raw)
                if "error" in resp:
                    return f"Error from tool: {resp['error']}"
                return resp.get("result", {}).get("content", "")
            except json.JSONDecodeError:
                return f"Error: Invalid JSON response from MCP server: {raw}"
    
    def close(self):
        self.process.terminate()
        self.process.wait()
