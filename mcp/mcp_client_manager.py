import os
import threading
from .mcp_process import MCPProcess
from .tool_registry import ToolRegistry
from observability.monitor import observe_span

MCP_GROUP_MAP = {
    "Company":   "mcp/servers/company_server.py",
    "Price":     "mcp/servers/price_server.py",
    "Market MCP": "mcp/servers/market_server.py",
    "FS MCP":    "mcp/servers/financial_statement_server.py",
    "News":      "mcp/servers/news_server.py",
    "VIX MCP":   "mcp/servers/vix_server.py",
    "TA MCP":    "mcp/servers/technical_indicator_server.py",
}

DEFAULT_BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_PREWARM_GROUPS = ["Price", "VIX MCP"]

class MCPClientManager:
    def __init__(self, base_path: str = None, prewarm: bool = None):
        self._processes = {}
        self._proc_lock = threading.Lock()
        self.base_path = base_path or DEFAULT_BASE_PATH
        self.tool_registry = ToolRegistry(self.base_path)

        if prewarm is None:
            prewarm = os.getenv("MCP_PREWARM", "true").lower().strip() == "true"
        if prewarm:
            self.prewarm_async(_DEFAULT_PREWARM_GROUPS)

    def prewarm_async(self, groups: list = None):
        """Khởi động sẵn các MCP subprocess trong background thread để tránh cold-start 3-4s ở câu đầu."""
        target_groups = groups or _DEFAULT_PREWARM_GROUPS
        def _worker():
            for g in target_groups:
                if g in MCP_GROUP_MAP:
                    try:
                        self.get_or_start(g)
                    except Exception:
                        pass
        t = threading.Thread(target=_worker, daemon=True)
        t.start()

    def get_or_start(self, group: str) -> MCPProcess:
        with self._proc_lock:
            if group not in self._processes:
                script_path = os.path.join(self.base_path, MCP_GROUP_MAP[group])
                self._processes[group] = MCPProcess(script_path)
            return self._processes[group]
    @observe_span(as_type="tool", name_fn=lambda self, tool_name, *args, **kwargs: f"tool: {tool_name}")
    def execute(self, tool_name: str, arguments: dict, groups: list) -> str:
        group = self.tool_registry.find_group(tool_name, groups)
        if not group:
            return f"Error: Tool {tool_name} not found in available groups {groups}"
            
        process = self.get_or_start(group)
        return process.call(tool_name, arguments)
        
    def close_all(self):
        for process in self._processes.values():
            process.close()
        self._processes.clear()
