import os
import sys
import requests
from dotenv import load_dotenv

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()

LLM_URL = os.getenv("LLM_BASE_URL", "http://172.16.221.211:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:q5")

def generate_answer(prompt, system_prompt=None, timeout=60):
    """
    Call Ollama LLM API to generate a response.
    """
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    }
    if system_prompt:
        payload["system"] = system_prompt

    try:
        resp = requests.post(
            f"{LLM_URL}/api/generate",
            json=payload,
            timeout=timeout
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"[-] Error calling Ollama LLM ({LLM_MODEL}): {e}")
        return f"Error: Không thể kết nối với LLM ({e})"

def answer_with_rag(query, context_chunks):
    """
    Construct RAG prompt from query and retrieved context chunks, then get answer from LLM.
    """
    context_str = ""
    sources = set()

    for idx, chunk in enumerate(context_chunks, 1):
        context_str += f"\n--- [Tài liệu {idx}: {chunk['title']}] ---\n{chunk['content']}\n"
        if chunk.get("url"):
            sources.add(f"{chunk['title']} ({chunk['url']})")

    system_prompt = (
        "Bạn là một trợ lý tài chính chứng khoán chuyên nghiệp. "
        "Hãy trả lời câu hỏi của người dùng dựa vào thông tin được cung cấp trong phần [BỐI CẢNH]. "
        "Nếu trong bối cảnh không có đủ thông tin, hãy thành thật trả lời là không tìm thấy thông tin."
    )

    user_prompt = f"""[BỐI CẢNH TIN TỨC / TÀI LIỆU]:
{context_str}

[CÂU HỎI]:
{query}

[YÊU CẦU TRẢ LỜI]:
Trả lời chi tiết, chính xác và trích dẫn các số liệu/nguồn tin nếu có trong bối cảnh.
"""

    print(f"[*] Calling LLM ({LLM_MODEL}) for RAG response...")
    answer = generate_answer(user_prompt, system_prompt=system_prompt)
    
    return {
        "query": query,
        "answer": answer,
        "sources": list(sources)
    }

if __name__ == "__main__":
    ans = generate_answer("Xin chào, bạn là AI gì?")
    print("LLM Response:", ans)
