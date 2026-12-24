from mcp.mcp_client_manager import MCPClientManager


class DataAggregator:
    """Quản lý tập trung kết nối MCPClientManager cho toàn bộ các Agent."""

    def __init__(self):
        self.mcp = MCPClientManager()
