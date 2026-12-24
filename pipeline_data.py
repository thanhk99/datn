import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from data_collector import (
    crawl_and_extract,
    save_crawled_data,
    LocalVectorStore,
    answer_with_rag
)

def run_full_rag_pipeline(query, max_results=2, engine="duckduckgo"):
    """
    Full End-to-End Autonomous Data Collection + ChromaDB Indexing + LLM RAG Pipeline.
    
    Step 1: Search and Crawl web articles.
    Step 2: Save raw JSON data to disk.
    Step 3: Chunk and Embed articles into local ChromaDB using Ollama E5 model.
    Step 4: Perform Vector Search for the query and pass retrieved context to Qwen3 LLM.
    """
    print("==================================================")
    print("      END-TO-END DATA CRAWL + CHROMADB + LLM RAG  ")
    print("==================================================")
    print(f"Query       : {query}")
    print(f"Engine      : {engine}")
    print(f"Max Results : {max_results}")
    print("--------------------------------------------------")

    # 1. Search & Crawl
    articles = crawl_and_extract(query=query, max_results=max_results, engine=engine)
    if not articles:
        print("[-] No articles fetched. Pipeline stopping.")
        return None

    # 2. Save JSON backup
    safe_prefix = "".join(c if c.isalnum() else "_" for c in query[:20])
    save_crawled_data(articles, filename_prefix=f"pipeline_{safe_prefix}")

    # 3. Index into ChromaDB
    print("\n--- STAGE 2: CHROMADB VECTOR STORE INDEXING ---")
    vstore = LocalVectorStore(collection_name="financial_news")
    vstore.add_articles(articles)

    # 4. Perform RAG Search & LLM Generation
    print("\n--- STAGE 3: VECTOR SEARCH & LLM GENERATION ---")
    retrieved_chunks = vstore.search_similar(query, top_k=3)
    
    rag_result = answer_with_rag(query=query, context_chunks=retrieved_chunks)

    print("\n==================================================")
    print("                  RAG ANSWER                      ")
    print("==================================================")
    print(rag_result["answer"])
    print("\n[Nguồn trích dẫn]:")
    for src in rag_result["sources"]:
        print(f" - {src}")
    print("==================================================")

    return rag_result

if __name__ == "__main__":
    query_input = "báo cáo tài chính FPT 2024"
    run_full_rag_pipeline(query=query_input, max_results=2, engine="duckduckgo")
