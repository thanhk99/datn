import os
import sys
import math
import requests
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_mcp_server import BaseMCPServer

QDRANT_URL = os.getenv("QDRANT_URL", "http://172.16.221.211:6333").rstrip("/")
SOCIAL_SUPPORT_COLLECTION = os.getenv("QDRANT_SOCIAL_SUPPORT_COLLECTION", "social_support_v1")


def _tokenize(text: str):
    cleaned = []
    for ch in (text or "").lower():
        if ch.isalnum() or ch.isspace():
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return [t for t in "".join(cleaned).split() if len(t) > 1]


class VIXServer(BaseMCPServer):
    def __init__(self):
        super().__init__()
        self._support_docs = None
        self._session = requests.Session()
        self._session.trust_env = False

    def _load_support_docs(self):
        if self._support_docs is not None:
            return self._support_docs
        docs = []
        offset = None
        while True:
            payload = {"limit": 100, "with_payload": True, "with_vector": False}
            if offset is not None:
                payload["offset"] = offset
            resp = self._session.post(
                f"{QDRANT_URL}/collections/{SOCIAL_SUPPORT_COLLECTION}/points/scroll",
                json=payload,
                timeout=8,
            )
            resp.raise_for_status()
            res = resp.json().get("result", {})
            pts = res.get("points", [])
            for p in pts:
                pl = p.get("payload") or {}
                title = pl.get("title", "")
                topic = pl.get("topic", "")
                content = pl.get("chunk_content", "")
                link = pl.get("link", "")
                tokens = _tokenize(f"{title} {title} {topic} {content}")
                docs.append({
                    "title": title,
                    "topic": topic,
                    "content": content,
                    "link": link,
                    "tf": Counter(tokens),
                    "len": max(len(tokens), 1),
                })
            offset = res.get("next_page_offset")
            if not offset or not pts:
                break
        self._support_docs = docs
        return docs

    def _search_social_support(self, query: str, top_k: int = 3) -> str:
        docs = self._load_support_docs()
        if not docs:
            return f"Không tìm thấy tài liệu hỗ trợ VIX cho '{query}'."

        q_tokens = _tokenize(query)
        if not q_tokens:
            return f"Không tìm thấy tài liệu hỗ trợ VIX cho '{query}'."

        n_docs = len(docs)
        avg_len = sum(d["len"] for d in docs) / n_docs
        df = Counter()
        for t in set(q_tokens):
            df[t] = sum(1 for d in docs if d["tf"][t] > 0)

        q_lower = query.lower()
        scored = []
        for d in docs:
            score = 0.0
            for t in q_tokens:
                tf = d["tf"][t]
                if tf > 0:
                    idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                    score += idf * (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * d["len"] / avg_len))
            if d["title"] and d["title"].lower() in q_lower:
                score += 5.0
            if score > 0:
                scored.append((score, d))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_docs = scored[:top_k]
        if not top_docs:
            return f"Không tìm thấy tài liệu hỗ trợ VIX phù hợp cho '{query}'."

        parts = [f"Kết quả tra cứu từ Qdrant ({SOCIAL_SUPPORT_COLLECTION}) cho '{query}':"]
        for idx, (_, d) in enumerate(top_docs, 1):
            snippet = d["content"].replace("\\n", "\n").strip()
            if len(snippet) > 900:
                snippet = snippet[:900] + "..."
            parts.append(
                f"\n[{idx}] {d['title']} (Chủ đề: {d['topic']})\n"
                f"Nguồn: {d['link']}\n"
                f"Nội dung:\n{snippet}"
            )
        return "\n".join(parts)

    def call_tool(self, tool_name: str, args: dict) -> str:
        try:
            if tool_name == "company_margin_at_vix":
                symbol = args.get("symbol", "")
                return f"Margin rate at VIX for {symbol}: [Margin Rate]"
            elif tool_name == "vix_search":
                query = args.get("query", "")
                return self._search_social_support(query, top_k=3)
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"API Error in {tool_name}: {str(e)}"

if __name__ == "__main__":
    server = VIXServer()
    server.run()
