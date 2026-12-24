import os
import sys
import requests
import chromadb
from dotenv import load_dotenv

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()

EMB_URL = os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434")
EMB_MODEL = os.getenv("EMBEDDING_MODEL", "jeffh/intfloat-multilingual-e5-large-instruct:Q8_0")
CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "chroma_db")

def get_embedding(text):
    """
    Generate embedding vector using Ollama embedding API.
    """
    try:
        resp = requests.post(
            f"{EMB_URL}/api/embeddings",
            json={"model": EMB_MODEL, "prompt": text},
            timeout=30
        )
        resp.raise_for_status()
        return resp.json().get("embedding", [])
    except Exception as e:
        print(f"[-] Error getting embedding: {e}")
        return []

class OllamaEmbeddingFunction:
    """
    ChromaDB Custom Embedding Function using Ollama.
    """
    def name(self) -> str:
        return "OllamaEmbeddingFunction"

    def embed_documents(self, input):
        if isinstance(input, str):
            input = [input]
        embeddings = []
        for text in input:
            vec = get_embedding(text)
            embeddings.append(vec)
        return embeddings

    def embed_query(self, input):
        if isinstance(input, str):
            input = [input]
        embeddings = []
        for text in input:
            vec = get_embedding(text)
            embeddings.append(vec)
        return embeddings

    def __call__(self, input):
        return self.embed_documents(input)



def chunk_text(text, chunk_size=800, overlap=100):
    """
    Split text into overlapping chunks.
    """
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

class LocalVectorStore:
    def __init__(self, collection_name="financial_docs"):
        os.makedirs(CHROMA_DB_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.embedding_fn = OllamaEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn
        )

    def add_articles(self, articles):
        """
        Chunk and index a list of article dicts into ChromaDB.
        """
        documents = []
        metadatas = []
        ids = []

        total_chunks = 0
        for art_idx, art in enumerate(articles):
            full_text = art.get("full_text", "")
            title = art.get("extracted_title") or art.get("search_title", "")
            url = art.get("url", "")
            
            if not full_text:
                continue

            chunks = chunk_text(full_text)
            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"art_{art_idx}_chk_{chunk_idx}_{hash(url) % 1000000}"
                documents.append(chunk)
                metadatas.append({
                    "title": title,
                    "url": url,
                    "chunk_index": chunk_idx,
                    "total_chunks": len(chunks)
                })
                ids.append(chunk_id)
                total_chunks += 1

        if documents:
            print(f"[*] Indexing {total_chunks} text chunks into ChromaDB...")
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"[+] Successfully indexed {total_chunks} chunks.")

    def search_similar(self, query, top_k=3):
        """
        Search ChromaDB for chunks similar to the query.
        """
        print(f"[*] Querying ChromaDB for: '{query}' (top_k={top_k})")
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        matches = []
        if results and results.get("documents"):
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            dists = results["distances"][0] if results.get("distances") else [0]*len(docs)

            for doc, meta, dist in zip(docs, metas, dists):
                matches.append({
                    "content": doc,
                    "title": meta.get("title", ""),
                    "url": meta.get("url", ""),
                    "distance": dist
                })
        return matches

if __name__ == "__main__":
    vstore = LocalVectorStore()
    sample_art = [{
        "extracted_title": "Báo cáo tài chính FPT 2024",
        "url": "https://fpt.com",
        "full_text": "Tập đoàn FPT công bố doanh thu năm 2024 đạt 52.870 tỷ đồng, tăng trưởng 20% so với năm 2023. Lợi nhuận trước thuế đạt 9.200 tỷ đồng."
    }]
    vstore.add_articles(sample_art)
    res = vstore.search_similar("Doanh thu FPT 2024")
    print("Search Result:", res)
