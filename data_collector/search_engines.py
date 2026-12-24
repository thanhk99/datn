import os
import requests
import warnings
import urllib3
from dotenv import load_dotenv

# Suppress runtime warnings and insecure SSL warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*duckduckgo_search.*")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Load env variables for API keys
load_dotenv()

class SearchResult:
    def __init__(self, title, link, snippet, date=None, source=None):
        self.title = title
        self.link = link
        self.snippet = snippet
        self.date = date
        self.source = source

    def to_dict(self):
        return {
            "title": self.title,
            "link": self.link,
            "snippet": self.snippet,
            "date": self.date,
            "source": self.source
        }

    def __repr__(self):
        return f"SearchResult(title={self.title}, link={self.link}, date={self.date})"

def search_serpapi_news(query, max_results=5):
    """
    Search latest breaking news using Google News via SerpApi
    """
    api_key = os.getenv("SerpAPI") or os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI")
    if not api_key:
        return []
    
    try:
        url = "https://serpapi.com/search"
        params = {
            "engine": "google_news",
            "q": query,
            "api_key": api_key,
            "gl": "vn",
            "hl": "vi"
        }
        response = requests.get(url, params=params, verify=False, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        news_items = data.get("news_results", [])
        for r in news_items[:max_results]:
            results.append(SearchResult(
                title=r.get("title", ""),
                link=r.get("link", ""),
                snippet=r.get("snippet", "") or r.get("title", ""),
                date=r.get("date"),
                source=r.get("source", {}).get("name") if isinstance(r.get("source"), dict) else str(r.get("source", ""))
            ))
        return results
    except Exception as e:
        # Fallback to standard Google Search via SerpApi if google_news is unavailable
        return search_serpapi_organic(query, max_results)

def search_serpapi_organic(query, max_results=5):
    """
    Search standard Google organic results via SerpApi
    """
    api_key = os.getenv("SerpAPI") or os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI")
    if not api_key:
        return []
    
    try:
        url = "https://serpapi.com/search"
        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "vn",
            "hl": "vi",
            "num": max_results
        }
        response = requests.get(url, params=params, verify=False, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for r in data.get("organic_results", [])[:max_results]:
            results.append(SearchResult(
                title=r.get("title", ""),
                link=r.get("link", ""),
                snippet=r.get("snippet", ""),
                date=r.get("date"),
                source=r.get("displayed_link", "")
            ))
        return results
    except Exception as e:
        return []

def search_tavily(query, max_results=5):
    """
    Search using Tavily API
    """
    api_key = os.getenv("TAVILY_API_KEY") or os.getenv("TAVILY")
    if not api_key:
        return []
    
    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=api_key)
        response = tavily.search(query=query, max_results=max_results, search_depth="advanced")
        
        results = []
        for r in response.get("results", []):
            results.append(SearchResult(
                title=r.get("title", ""),
                link=r.get("url", ""),
                snippet=r.get("content", ""),
                date=r.get("published_date")
            ))
        return results
    except Exception as e:
        return []

def search_duckduckgo(query, max_results=5):
    """
    Search using DuckDuckGo (Free fallback)
    """
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
            if not raw_results:
                raw_results = list(ddgs.text(query, region="vn-vi", max_results=max_results))
            if not raw_results:
                raw_results = list(ddgs.text(query, region="wt-wt", max_results=max_results))

            for r in raw_results:
                results.append(SearchResult(
                    title=r.get("title", ""),
                    link=r.get("href", "") or r.get("link", "") or r.get("url", ""),
                    snippet=r.get("body", "") or r.get("snippet", "")
                ))
        return results
    except Exception as e:
        return []

def unified_search(query, max_results=4, prefer_news=True):
    """
    Multi-engine Search Pipeline:
    1. Google News / Google Organic (SerpApi) -> Highest freshness & quality
    2. Tavily Search API
    3. DuckDuckGo (Fallback)
    """
    # 1. Try SerpApi Google News
    if prefer_news:
        results = search_serpapi_news(query, max_results=max_results)
        if results:
            return results

    # 2. Try SerpApi Google Organic
    results = search_serpapi_organic(query, max_results=max_results)
    if results:
        return results

    # 3. Try Tavily
    results = search_tavily(query, max_results=max_results)
    if results:
        return results

    # 4. Fallback to DuckDuckGo
    return search_duckduckgo(query, max_results=max_results)

# Backward compatibility alias
search_serpapi = search_serpapi_organic

