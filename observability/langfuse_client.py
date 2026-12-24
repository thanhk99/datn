import os
import requests
from dotenv import load_dotenv

load_dotenv()


def _is_langfuse_reachable(host: str, timeout: float = 1.5) -> bool:
    """Kiểm tra nhanh Langfuse server có đang chạy không để tránh treo flush timeout."""
    try:
        s = requests.Session()
        s.trust_env = False
        r = s.get(f"{host.rstrip('/')}/api/public/health", timeout=timeout)
        return r.status_code < 500
    except Exception:
        return False


def get_langfuse_client():
    enabled = os.getenv("LANGFUSE_ENABLED", "true").lower().strip() == "true"
    if not enabled:
        return None

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    host = (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST", "http://localhost:3300")).strip().strip('"')

    if not (public_key and secret_key):
        return None

    force = os.getenv("LANGFUSE_FORCE", "false").lower().strip() == "true"
    if not force and not _is_langfuse_reachable(host):
        print(f"⚠️ [Langfuse] Server {host} chưa bật — tạm bỏ qua tracing để tránh timeout.", flush=True)
        return None

    try:
        from langfuse import Langfuse
        client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        print(f"✅ [Langfuse] Đã kết nối tracing tới {host}", flush=True)
        return client
    except Exception as e:
        print(f"⚠️ [Langfuse] Không thể khởi tạo client ({e}).", flush=True)
        return None


langfuse_client = get_langfuse_client()
