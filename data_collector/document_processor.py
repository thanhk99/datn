import urllib3
import urllib.request
import requests
import warnings
import trafilatura
from bs4 import BeautifulSoup

# Disable insecure request warnings when SSL verification is bypassed (verify=False)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings('ignore', message='.*Unverified HTTPS request.*')
warnings.filterwarnings('ignore', category=urllib3.exceptions.InsecureRequestWarning)
try:
    requests.packages.urllib3.disable_warnings()
except AttributeError:
    pass

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'vi,en-US;q=0.7,en;q=0.3',
}

def fetch_html(url, timeout=10):
    """
    Fetch raw HTML from a URL using requests.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
        response.raise_for_status()
        # Ensure correct encoding detection
        if response.encoding == 'ISO-8859-1':
            response.encoding = response.apparent_encoding
        return response.text
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None

def extract_content(url):
    """
    Extract title and main clean text content from a URL.
    Uses trafilatura first, falls back to BeautifulSoup.
    """
    html = fetch_html(url)
    if not html:
        return {
            "url": url,
            "title": "",
            "text": "",
            "status": "error_fetch"
        }

    # 1. Try Trafilatura (best for article extraction)
    extracted_text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        no_fallback=False
    )
    
    # Extract metadata using trafilatura
    metadata = trafilatura.extract_metadata(html)
    title = metadata.title if metadata and metadata.title else ""

    # 2. Fallback to BeautifulSoup if trafilatura failed to get meaningful text
    if not extracted_text or len(extracted_text.strip()) < 100:
        soup = BeautifulSoup(html, 'html.parser')
        
        if not title:
            title_tag = soup.find('title')
            title = title_tag.get_text(strip=True) if title_tag else ""
        
        # Remove script and style elements
        for script in soup(["script", "style", "header", "footer", "nav", "aside"]):
            script.decompose()
            
        # Get text
        extracted_text = soup.get_text(separator='\n', strip=True)

    return {
        "url": url,
        "title": title,
        "text": extracted_text if extracted_text else "",
        "status": "success" if extracted_text else "error_parse"
    }

if __name__ == "__main__":
    test_url = "https://vnexpress.net"
    print(f"Testing extraction for: {test_url}")
    res = extract_content(test_url)
    print(f"Status: {res['status']}")
    print(f"Title: {res['title']}")
    print(f"Text snippet: {res['text'][:300]}...")
