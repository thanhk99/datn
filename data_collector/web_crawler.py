import os
import sys
import json
import time
from datetime import datetime

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure relative imports inside package work
from .search_engines import search_duckduckgo, search_tavily, search_serpapi
from .document_processor import extract_content

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "crawled_data")

def crawl_and_extract(query, max_results=3, engine="duckduckgo"):
    """
    Search for a query and crawl the HTML content of the top result URLs.
    
    Args:
        query (str): The search query (e.g. "báo cáo tài chính FPT 2024").
        max_results (int): Maximum number of search results to crawl.
        engine (str): 'duckduckgo', 'tavily', or 'serpapi'.
        
    Returns:
        list: List of dicts containing metadata and full extracted text.
    """
    print(f"[*] Starting search with engine '{engine}' for query: '{query}'")
    
    if engine.lower() == "tavily":
        search_results = search_tavily(query, max_results=max_results)
    elif engine.lower() == "serpapi":
        search_results = search_serpapi(query, max_results=max_results)
    else:
        search_results = search_duckduckgo(query, max_results=max_results)

    if not search_results:
        print("[-] No search results found.")
        return []

    crawled_articles = []
    
    for idx, item in enumerate(search_results, 1):
        print(f"\n[{idx}/{len(search_results)}] Fetching URL: {item.link}")
        doc = extract_content(item.link)
        
        article_record = {
            "query": query,
            "search_title": item.title,
            "url": item.link,
            "snippet": item.snippet,
            "extracted_title": doc.get("title", ""),
            "full_text": doc.get("text", ""),
            "status": doc.get("status", ""),
            "char_count": len(doc.get("text", "")),
            "crawled_at": datetime.now().isoformat()
        }
        
        crawled_articles.append(article_record)
        time.sleep(1) # Gentle delay between requests

    return crawled_articles

def save_crawled_data(data, filename_prefix="crawl"):
    """
    Save list of crawled article dicts to a JSON file in output/crawled_data.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.json"
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    print(f"\n[+] Successfully saved {len(data)} crawled articles to: {filepath}")
    return filepath
